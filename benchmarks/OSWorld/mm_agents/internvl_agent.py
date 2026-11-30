"""ScaleCUA-style GUI agent for InternVL3.5 on OSWorld.

Implements the prompt format documented at
https://huggingface.co/OpenGVLab/ScaleCUA-3B (Reasoned Action Mode):
the model emits <think>/<operation>/<action> blocks, and <action>
contains pyautogui-style function calls (click, doubleClick, write,
hotkey, scroll, drag, terminate, ...) with absolute pixel coordinates
in the *resized* image frame. We rescale those back to the original
screen dimensions before handing pyautogui code to the OSWorld env.
"""

import ast
import base64
import logging
import os
import re
import time
from io import BytesIO
from typing import Dict, List, Optional, Tuple

import openai
from PIL import Image

from mm_agents.utils.qwen_vl_utils import smart_resize


logger: Optional[logging.Logger] = None
MAX_RETRY_TIMES = 5

# ScaleCUA-3B preprocessor defaults: factor=28 (Qwen2VL patch grid),
# min/max pixels mirror the AutoProcessor kwargs in the model card.
SMART_RESIZE_KWARGS = dict(factor=28, min_pixels=3136, max_pixels=2109744)

SYSTEM_PROMPT = """You are an autonomous GUI agent operating on the **Linux (Ubuntu)** platform. Your primary function is to analyze screen captures and perform appropriate UI actions to complete assigned tasks.

## Action Space
def click(
    x: float | None = None,
    y: float | None = None,
    clicks: int = 1,
    button: str = "left",
) -> None:
    \"\"\"Clicks on the screen at the specified coordinates.\"\"\"
    pass

def doubleClick(
    x: float | None = None,
    y: float | None = None,
    button: str = "left",
) -> None:
    \"\"\"Performs a double click.\"\"\"
    pass

def rightClick(x: float | None = None, y: float | None = None) -> None:
    \"\"\"Performs a right mouse button click.\"\"\"
    pass

def scroll(clicks: int, x: float | None = None, y: float | None = None) -> None:
    \"\"\"Performs a scroll of the mouse scroll wheel. Positive clicks scroll up, negative scroll down.\"\"\"
    pass

def moveTo(x: float, y: float) -> None:
    \"\"\"Move the mouse to the specified coordinates.\"\"\"
    pass

def dragTo(
    x: float | None = None, y: float | None = None, button: str = "left"
) -> None:
    \"\"\"Performs a drag-to action from the current cursor position to (x, y).\"\"\"
    pass

def press(keys: str | list[str], presses: int = 1) -> None:
    \"\"\"Performs a keyboard key press.\"\"\"
    pass

def hotkey(*args: str) -> None:
    \"\"\"Performs key down presses on the arguments passed in order, then performs key releases in reverse order.\"\"\"
    pass

def keyDown(key: str) -> None:
    \"\"\"Performs a keyboard key press without the release.\"\"\"
    pass

def keyUp(key: str) -> None:
    \"\"\"Performs a keyboard key release.\"\"\"
    pass

def write(message: str) -> None:
    \"\"\"Write the specified text.\"\"\"
    pass

def call_user() -> None:
    \"\"\"Call the user.\"\"\"
    pass

def wait(seconds: int = 3) -> None:
    \"\"\"Wait for the change to happen.\"\"\"
    pass

def response(answer: str) -> None:
    \"\"\"Answer a question or provide a response to a user query.\"\"\"
    pass

def terminate(status: str = "success", info: str | None = None) -> None:
    \"\"\"Terminate the current task with a status (success or failure).\"\"\"
    pass

## Input Specification
- Screenshot of the current screen + task description + your past interaction history with UI to finish assigned tasks.

## Output Format
<think>
[Your reasoning process here]
</think>
<operation>
[Next intended operation description]
</operation>
<action>
[A set of executable action command]
</action>

## Note
- Avoid actions that would lead to invalid states.
- The generated action(s) must exist within the defined action space.
- The reasoning process, operation and action(s) in your response should be enclosed within <think></think>, <operation></operation> and <action></action> tags, respectively."""

USER_PROMPT_TEMPLATE = """Please generate the next move according to the UI screenshot, the task and previous operations.

Task:
{instruction}

Previous operations:
{history}"""


_TAG_RE = {
    "think":     re.compile(r"<think>(.*?)</think>",         re.DOTALL),
    "operation": re.compile(r"<operation>(.*?)</operation>", re.DOTALL),
    "action":    re.compile(r"<action>(.*?)</action>",       re.DOTALL),
}


def _extract_tag(text: str, tag: str) -> str:
    m = _TAG_RE[tag].search(text or "")
    return m.group(1).strip() if m else ""


def _process_image(image_bytes: bytes) -> Tuple[str, int, int]:
    """Smart-resize per ScaleCUA preprocessor; return (b64_png, w, h)."""
    image = Image.open(BytesIO(image_bytes))
    width, height = image.size
    new_h, new_w = smart_resize(height=height, width=width, **SMART_RESIZE_KWARGS)
    image = image.resize((new_w, new_h))
    buf = BytesIO()
    image.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("utf-8"), new_w, new_h


class InternVLAgent:
    def __init__(
        self,
        platform: str = "ubuntu",
        model: str = "internvl",
        max_tokens: int = 40960,
        top_p: float = 0.95,
        temperature: float = 0.6,
        action_space: str = "pyautogui",
        observation_type: str = "screenshot",
        history_n: int = 4,
        presence_penalty: float = 0.0,
        seed: int = 1234,
    ):
        assert action_space == "pyautogui", "InternVLAgent only emits pyautogui code"
        assert observation_type == "screenshot", "InternVLAgent is screenshot-only"
        self.platform = platform
        self.model = model
        self.max_tokens = max_tokens
        self.top_p = top_p
        self.temperature = temperature
        self.action_space = action_space
        self.observation_type = observation_type
        self.history_n = history_n
        self.presence_penalty = presence_penalty
        self.seed = seed
        self.operations: List[str] = []
        self.responses: List[str] = []

    def reset(self, _logger=None, vm_ip=None):
        global logger
        logger = _logger if _logger is not None else logging.getLogger("desktopenv.internvl_agent")
        self.operations = []
        self.responses = []
        self.vm_ip = vm_ip

    # ------------------------------------------------------------------ predict

    def predict(self, instruction: str, obs: Dict) -> Tuple[str, List[str]]:
        screenshot_bytes = obs["screenshot"]
        original_w, original_h = Image.open(BytesIO(screenshot_bytes)).size
        b64_image, proc_w, proc_h = _process_image(screenshot_bytes)

        if self.operations:
            recent = self.operations[-self.history_n:]
            offset = len(self.operations) - len(recent)
            history_str = "\n".join(
                f"Step {offset + i + 1}: {op}" for i, op in enumerate(recent)
            )
        else:
            history_str = "None"

        user_prompt = USER_PROMPT_TEMPLATE.format(
            instruction=instruction, history=history_str
        )
        messages = [
            {"role": "system", "content": [{"type": "text", "text": SYSTEM_PROMPT}]},
            {
                "role": "user",
                "content": [
                    {
                        "type": "image_url",
                        "image_url": {"url": f"data:image/png;base64,{b64_image}"},
                    },
                    {"type": "text", "text": user_prompt},
                ],
            },
        ]

        response_text = self._call_llm(messages) or ""
        logger.info("RESPONSE: %s", response_text)

        operation = _extract_tag(response_text, "operation") or "(no <operation> tag)"
        action_block = _extract_tag(response_text, "action")
        self.operations.append(operation)
        self.responses.append(response_text)

        actions = _convert_action_block(
            action_block, proc_w, proc_h, original_w, original_h
        )
        if not actions:
            logger.warning(
                "No parseable actions in response; defaulting to WAIT. "
                "Raw response head: %r",
                (response_text or "")[:400],
            )
            actions = ["WAIT"]
        logger.info(
            "ACTIONS (orig=%dx%d, proc=%dx%d): %s",
            original_w, original_h, proc_w, proc_h, actions,
        )
        return response_text, actions

    # ------------------------------------------------------------------ llm

    def _call_llm(self, messages) -> str:
        base_url = os.environ.get("OPENAI_BASE_URL", "http://localhost:8000/v1")
        api_key = os.environ.get("OPENAI_API_KEY", "sk-123")
        client = openai.OpenAI(base_url=base_url, api_key=api_key)

        for attempt in range(1, MAX_RETRY_TIMES + 1):
            logger.info(
                f"[InternVL] generating with model={self.model} (attempt {attempt}/{MAX_RETRY_TIMES})"
            )
            try:
                resp = client.chat.completions.create(
                    model=self.model,
                    messages=messages,
                    max_tokens=self.max_tokens,
                    temperature=self.temperature,
                    top_p=self.top_p,
                    presence_penalty=self.presence_penalty,
                    seed=self.seed,
                )
                return resp.choices[0].message.content or ""
            except Exception as e:
                logger.error(f"[InternVL] error: {e}")
                if attempt == MAX_RETRY_TIMES:
                    return ""
                time.sleep(5)
        return ""


# --- action block parser --------------------------------------------------

def _call_name(node: ast.expr) -> Optional[str]:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        return node.attr
    return None


def _eval_const(node: ast.expr):
    return ast.literal_eval(node)


def _kw(call: ast.Call, name: str, default=None):
    for k in call.keywords:
        if k.arg == name:
            return _eval_const(k.value)
    return default


def _pos(call: ast.Call, idx: int, default=None):
    if idx < len(call.args):
        return _eval_const(call.args[idx])
    return default


def _convert_action_block(
    block: str, proc_w: int, proc_h: int, orig_w: int, orig_h: int
) -> List[str]:
    """Parse <action> body and produce one OSWorld-executable string per call.

    OSWorld accepts either a pyautogui snippet (auto-prefixed with
    `import pyautogui; import time; pyautogui.FAILSAFE = False;`) or one of
    the special tokens 'WAIT' / 'DONE' / 'FAIL'.
    """
    if not block:
        return []
    try:
        tree = ast.parse(block, mode="exec")
    except SyntaxError as e:
        logger.warning(f"action block parse error: {e!r}; raw: {block!r}")
        return []

    sx, sy = orig_w / proc_w, orig_h / proc_h

    def rescale(x, y) -> Tuple[int, int]:
        # ScaleCUA-fine-tuned models emit absolute pixels in the resized
        # image frame. Base InternVL (and many other VLMs) instead emit
        # normalized [0, 1] fractions of the screen. Handle both: any pair
        # where both coords lie in [0, 2) is treated as a fraction of the
        # original screen — pixel (1.5, 1.5) is never meaningful in practice.
        fx, fy = float(x), float(y)
        if 0.0 <= fx < 2.0 and 0.0 <= fy < 2.0:
            return int(round(fx * orig_w)), int(round(fy * orig_h))
        return int(round(fx * sx)), int(round(fy * sy))

    out: List[str] = []
    for node in tree.body:
        if not isinstance(node, ast.Expr) or not isinstance(node.value, ast.Call):
            continue
        call = node.value
        fname = _call_name(call.func)
        if fname is None:
            continue
        try:
            snippet = _convert_call(fname, call, rescale)
        except Exception as e:
            logger.warning(f"convert {fname}(...) failed: {e!r}")
            continue
        if snippet:
            out.append(snippet)
    return out


def _convert_call(fname: str, call: ast.Call, rescale) -> Optional[str]:
    if fname == "click":
        x = _pos(call, 0, _kw(call, "x"))
        y = _pos(call, 1, _kw(call, "y"))
        clicks = _pos(call, 2, _kw(call, "clicks", 1))
        button = _pos(call, 3, _kw(call, "button", "left"))
        if x is None or y is None:
            target = "()"
        else:
            rx, ry = rescale(x, y)
            target = f"({rx}, {ry})"
        if button == "right":
            return f"pyautogui.rightClick{target}"
        if button == "middle":
            return f"pyautogui.middleClick{target}"
        if int(clicks or 1) >= 2:
            return f"pyautogui.doubleClick{target}"
        return f"pyautogui.click{target}"

    if fname == "doubleClick":
        x = _pos(call, 0, _kw(call, "x"))
        y = _pos(call, 1, _kw(call, "y"))
        if x is None or y is None:
            return "pyautogui.doubleClick()"
        rx, ry = rescale(x, y)
        return f"pyautogui.doubleClick({rx}, {ry})"

    if fname == "rightClick":
        x = _pos(call, 0, _kw(call, "x"))
        y = _pos(call, 1, _kw(call, "y"))
        if x is None or y is None:
            return "pyautogui.rightClick()"
        rx, ry = rescale(x, y)
        return f"pyautogui.rightClick({rx}, {ry})"

    if fname == "moveTo":
        x = _pos(call, 0, _kw(call, "x"))
        y = _pos(call, 1, _kw(call, "y"))
        if x is None or y is None:
            return None
        rx, ry = rescale(x, y)
        return f"pyautogui.moveTo({rx}, {ry})"

    if fname == "dragTo":
        x = _pos(call, 0, _kw(call, "x"))
        y = _pos(call, 1, _kw(call, "y"))
        button = _pos(call, 2, _kw(call, "button", "left"))
        if x is None or y is None:
            return None
        rx, ry = rescale(x, y)
        return f"pyautogui.dragTo({rx}, {ry}, button={button!r})"

    if fname == "scroll":
        clicks = int(_pos(call, 0, _kw(call, "clicks", 0)) or 0)
        x = _pos(call, 1, _kw(call, "x"))
        y = _pos(call, 2, _kw(call, "y"))
        if x is not None and y is not None:
            rx, ry = rescale(x, y)
            return f"pyautogui.scroll({clicks}, {rx}, {ry})"
        return f"pyautogui.scroll({clicks})"

    if fname == "press":
        keys = _pos(call, 0, _kw(call, "keys"))
        presses = int(_pos(call, 1, _kw(call, "presses", 1)) or 1)
        return f"pyautogui.press({keys!r}, presses={presses})"

    if fname == "hotkey":
        args = [_eval_const(a) for a in call.args]
        return f"pyautogui.hotkey({', '.join(repr(a) for a in args)})"

    if fname == "keyDown":
        key = _pos(call, 0, _kw(call, "key"))
        return f"pyautogui.keyDown({key!r})"

    if fname == "keyUp":
        key = _pos(call, 0, _kw(call, "key"))
        return f"pyautogui.keyUp({key!r})"

    if fname == "write":
        msg = _pos(call, 0, _kw(call, "message", ""))
        return f"pyautogui.typewrite({msg!r}, interval=0.05)"

    if fname == "wait":
        return "WAIT"

    if fname == "terminate":
        status = _pos(call, 0, _kw(call, "status", "success"))
        return "DONE" if status == "success" else "FAIL"

    if fname in ("response", "call_user"):
        # OSWorld doesn't have a "say something to the user" channel;
        # treat response() as completion and call_user() as failure.
        return "DONE" if fname == "response" else "FAIL"

    logger.warning(f"unknown action: {fname}(...)")
    return None
