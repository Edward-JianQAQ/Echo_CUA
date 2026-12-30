"""Talk to a running EchoTree server with the OpenAI SDK.

    python -m echotree.server --config configs/server-opencua-7b.yaml --port 8000     # in another shell
    python examples/quickstart.py --image screenshot.png

Two calls of one episode are sent. EchoTree drafts the second response from the first one (intra-task history)
and from the GRU drafter, and the server reports how many verification passes each call took.
"""
import argparse
import base64
import uuid

from openai import OpenAI


def image_part(path):
    with open(path, "rb") as file:
        data = base64.b64encode(file.read()).decode()
    return {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{data}"}}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--base-url", default="http://127.0.0.1:8000/v1")
    parser.add_argument("--api-key", default="EMPTY")
    parser.add_argument("--model", default="opencua-7b", help="the server's served_model_name")
    parser.add_argument("--image", required=True, help="a PNG screenshot")
    parser.add_argument("--prompt", default="Describe what is on this screen, then say which element you would click "
                                            "to open the settings.")
    args = parser.parse_args()

    client = OpenAI(base_url=args.base_url, api_key=args.api_key)
    episode = uuid.uuid4().hex                      # one id per task run
    messages = [{"role": "user", "content": [image_part(args.image), {"type": "text", "text": args.prompt}]}]
    for call in (1, 2):
        response = client.chat.completions.create(model=args.model, messages=messages, max_tokens=256, temperature=0,
                                                  extra_headers={"X-EchoTree-Episode": episode})
        stats = response.model_extra["echotree"]
        tokens = response.usage.completion_tokens
        seconds = "" if stats.get("decode_s") is None else f", decode {stats['decode_s']:.2f} s"
        print(f"call {call}: {tokens} tokens in {stats['decode_passes']} verification passes "
              f"({tokens / max(stats['decode_passes'], 1):.2f} tokens per pass){seconds}")
        print(response.choices[0].message.content[:300], "\n")


if __name__ == "__main__":
    main()
