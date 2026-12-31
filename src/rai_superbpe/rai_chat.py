"""ChatML controls come from the Jinja template. All interpolated data stays literal."""
from uuid import uuid4

try:
    from transformers.utils.chat_template_utils import _normalize_chat_messages
except ImportError:
    # SGLang 1.0 pins Transformers 5.19, before the message-object helper.
    def _normalize_chat_messages(chat):
        messages = getattr(chat, "messages", chat)
        return [{k: v for k, v in msg.items() if v is not None} for msg in messages]

from .stream import _ROLES


class RAIChatMixin:
    def apply_chat_template(self, conversation, tools=None, documents=None, chat_template=None,
                            add_generation_prompt=False, continue_final_message=False, tokenize=True,
                            sanitize_control_tokens=None, padding=False, truncation=False,
                            max_length=None, return_tensors=None, return_dict=True,
                            return_assistant_tokens_mask=False, tokenizer_kwargs=None, **kwargs):
        """Render RAI ChatML. Only markers explicitly tagged in the template become control IDs."""
        if return_assistant_tokens_mask and (not tokenize or not return_dict or continue_final_message):
            raise ValueError("Assistant masks require tokenized, complete messages and return_dict=True")
        batched = isinstance(conversation, (tuple, list)) and conversation and (
            isinstance(conversation[0], (list, tuple)) or hasattr(conversation[0], "messages"))
        chats = []
        for chat in conversation if batched else [conversation]:
            messages = _normalize_chat_messages(chat)
            if not messages:
                raise ValueError("Expected at least one message")
            for msg in messages:
                if msg.get("role") not in _ROLES:
                    raise ValueError("Invalid ChatML role")
                if msg["role"] != "assistant" and (msg.get("reasoning_content") or msg.get("tool_calls")):
                    raise ValueError("Only assistant messages carry reasoning or tool calls")
                content = msg.get("content", "")
                if isinstance(content, list):
                    if any(not isinstance(p, dict) or p.get("type") != "text"
                           or not isinstance(p.get("text"), str) for p in content):
                        raise ValueError("RAI supports text content blocks only")
                    msg["content"] = "".join(p["text"] for p in content)
                elif not isinstance(content, str):
                    raise TypeError("Expected text or a list of text content blocks")
            chats.append(messages)

        # A fresh delimiter prevents the same spelling in content, nested tool
        # arguments or JSON keys from creating a control. Keep the template
        # source constant for the Jinja compilation cache.
        marker = uuid4().hex if tokenize else ""
        rendered = super().apply_chat_template(
            chats if batched else chats[0], tools=tools, documents=documents, chat_template=chat_template,
            add_generation_prompt=add_generation_prompt, continue_final_message=continue_final_message,
            tokenize=False, sanitize_control_tokens=False, rai_marker=marker, **kwargs)
        if not tokenize:
            return rendered
        options = dict(tokenizer_kwargs or {})
        options.update(add_special_tokens=False, _rai_marker=marker, _rai_assistant=return_assistant_tokens_mask)
        batch = self(rendered, padding=padding, truncation=truncation, max_length=max_length,
                     return_tensors=return_tensors, **options)
        return batch if return_dict else batch["input_ids"]


def chat_batch(engine, texts, marker, offsets, assistant_mask):
    """Batch all literal regions once, then interleave controls at their original offsets."""
    fragments, plans = [], []
    for text in texts:
        plan = []
        for i, part in enumerate(text.split(marker)):
            control = ""
            if i:
                head, closing, part = part.partition(">")
                control = head + closing
                idx = engine.token_to_id(control)
                if idx is None or idx >= 128:
                    raise ValueError(f"Unknown control {control!r} in the chat template")
            if control or part:
                plan.append((control, part))
                if part:
                    fragments.append(part)
        plans.append(plan)
    spans = offsets or assistant_mask
    encodings = iter(engine.encode_batch(fragments, literal=True) if spans else engine.raw_batch(fragments))
    rows = []
    for plan in plans:
        ids, mapping, mask = [], [], []
        pos, assistant = 0, False
        for control, part in plan:
            header = 0
            if control:
                if control in ("<|im_start|>", "<|im_end|>"):
                    assistant = False
                ids.append(engine.token_to_id(control))
                if offsets:
                    mapping.append((pos, pos + len(control)))
                if assistant_mask:
                    mask.append(int(assistant))
                pos += len(control)
                if control == "<|im_start|>" and part.startswith("assistant\n"):
                    assistant, header = True, len("assistant\n")
            if part:
                enc = next(encodings)
                ids.extend(enc.ids if spans else enc)
                if spans:
                    for start, end in enc.offsets:
                        if offsets:
                            mapping.append((pos + start, pos + end))
                        if assistant_mask:
                            mask.append(int(assistant and end > header))
                pos += len(part)
        row = {"input_ids": ids}
        if offsets:
            row["offset_mapping"] = mapping
        if assistant_mask:
            row["assistant_masks"] = mask
        rows.append(row)
    return rows
