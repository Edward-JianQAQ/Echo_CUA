"""A stand-in with the interface of OSWorld's GUI-Owl agent module, for tests without an OSWorld checkout.

It has what the adapter relies on: the module-level functions ``pil_to_base64`` and ``get_image_url``;
an agent whose ``predict`` appends to its history before it calls
``llm_client.chat.completions.create`` inside a retry loop that catches ``Exception``; a prompt whose
last two parts are the label "Current screenshot:" and the newest image; ``reset(runtime_logger)``.
"""
import base64
import io

from PIL import Image


def pil_to_base64(image):
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return base64.b64encode(buffer.getvalue()).decode("utf-8")


def get_image_url(encoded):
    raise RuntimeError("uploading screenshots is not available in tests")


class OwlAgent:
    def __init__(self, model="", api_url="", api_key="", history_n=1, top_p=0.9, temperature=0.0,
                 max_trajectory_length=50, **unused):
        self.model, self.history_n, self.top_p, self.temperature = model, history_n, top_p, temperature
        self.max_trajectory_length = max_trajectory_length
        self.llm_client = None
        self.image_format = "url"
        self.reset(None)

    def reset(self, runtime_logger):
        self.thoughts, self.actions, self.observations = [], [], []
        self.history_images, self.history_responses, self.history_conclusion = [], [], []

    def predict(self, instruction, obs):
        self.history_images.append(obs["screenshot"])
        self.observations.append({"screenshot": obs["screenshot"], "accessibility_tree": None})
        self.history_images = self.history_images[-self.history_n:]
        images = []
        for encoded in self.history_images:
            image = Image.open(io.BytesIO(encoded))
            images.append(image if image.mode == "RGB" else image.convert("RGB"))
        steps = "".join(f"Step {i + 1}: {c}\n" for i, c in enumerate(self.history_conclusion))
        content = [{"type": "text", "text": f"Instruction: {instruction}\nPrevious actions:\n{steps or 'No history.'}"}]
        shown = 0
        for index in range(len(self.history_responses)):
            if index + self.history_n > len(self.history_responses):
                content.append({"type": "text", "text": f"Screenshot of step {index + 1}:\n"})
                content.append({"type": "image_url", "image_url": {"url": get_image_url(pil_to_base64(images[shown]))}})
                shown += 1
        content.append({"type": "text", "text": "Current screenshot:\n"})
        content.append({"type": "image_url", "image_url": {"url": get_image_url(pil_to_base64(images[shown]))}})
        messages = [{"role": "system", "content": [{"type": "text", "text": "You are a helpful assistant."}]},
                    {"role": "user", "content": content}]
        prediction = None
        for _ in range(3):
            try:
                response = self.llm_client.chat.completions.create(
                    model=self.model, messages=messages, max_tokens=2048, temperature=self.temperature,
                    top_p=self.top_p, extra_body={"repetition_penalty": 1.05, "top_k": -1})
                prediction = response.choices[0].message.content
                break
            except Exception:
                continue
        if prediction is None:
            return "client error", ["DONE"]
        self.history_responses.append(prediction)
        self.thoughts.append(prediction)
        self.history_conclusion.append(prediction)
        click = f"pyautogui.click({len(self.history_responses)}, 1)"
        actions = [prediction if prediction in ("DONE", "FAIL") else click]
        self.actions.append(actions)
        return prediction, actions
