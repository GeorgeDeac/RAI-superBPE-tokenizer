"""Exact append-only SuperBPE tokenization and KV-prefix deltas for text and ChatML."""
from dataclasses import dataclass
import json
import re

# These patterns isolate an ASCII sentence mark followed by a space and a
# letter, or a newline followed by a letter. Never infer a cut just from the
# last character of a chunk. A following mark or whitespace can extend it.
_SPLITS = {
    r"[^\r\n\p{L}\p{N}]?\p{L}+" + suffix +
    r"| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"
    for suffix in (r"|\p{N}", r"(?:-\p{L}+)*|\p{N}{1,3}")
}
_LETTERS = "A-Za-zăâîșțĂÂÎȘȚ"
_ANCHOR = re.compile(rf"[.!?:;](?= [{_LETTERS}])|\n(?=[{_LETTERS}])")
_ROLES = {"system", "user", "assistant", "tool"}


@dataclass(frozen=True)
class TokenDelta:
    """Retain this many prefix IDs, discard the rest and append the replacement."""
    keep: int
    removed: int
    added: tuple[int, ...]
    encoded_chars: int

    def apply(self, ids):
        if len(ids) != self.keep + self.removed:
            raise ValueError("This update requires the previous token sequence")
        ids[self.keep:] = self.added


def _can_cut(tok):
    # A recognized splitting rule is necessary but insufficient. Neither stage
    # may combine the final separator with a token on the other side.
    if not tok._rai_normalizer or tok._split_pattern not in _SPLITS:
        return False
    used = {i for rule in tok.rules for i in rule if i < tok.cutoff}
    return all(not any(c in tok._pieces[tok.perm[i]] for c in b".!?:;\n") for i in used)


class TokenStream:
    """One mutable stream per request. A tokenizer may be shared across streams.

    Text appends are literal, even if a chunk contains a complete control string.
    Inserting a control by name seals all preceding text. If a safe lexical cut
    is unavailable, re-encode the entire open segment. No fixed rollback limit.
    """
    def __init__(self, tokenizer, text=""):
        self.tokenizer = tokenizer
        if not hasattr(tokenizer, "_stream_anchors"):
            tokenizer._stream_anchors = _can_cut(tokenizer)
        self._ids = []
        self._sealed = 0
        self._open = ""
        if text:
            self.append(text)

    @property
    def ids(self):
        return self._ids.copy()

    @property
    def committed(self):
        """Number of immutable IDs. The KV cache may also retain matching open IDs."""
        return self._sealed

    def cache_update(self, delta, cached_tokens):
        """Return (crop_to, input_ids) for a KV cache of the previous sequence.

        Call directly after append. Account for a cache which is shorter than
        the previous input, e.g. because the final sampled token isn't cached.
        """
        if not 0 <= cached_tokens <= delta.keep + delta.removed:
            raise ValueError("Invalid previous cache length")
        if delta.keep + len(delta.added) != len(self._ids) or tuple(self._ids[delta.keep:]) != delta.added:
            raise ValueError("Stale token delta")
        keep = min(delta.keep,cached_tokens)
        return keep,self._ids[keep:]

    def update_cache(self, delta, cache):
        """Crop a full-history, single-request DynamicCache. Return IDs to prefill."""
        cached = cache.get_seq_length()
        keep,remaining = self.cache_update(delta,cached)
        if keep < cached:
            # Negative counts remove this many positions in both old and new
            # Transformers releases. Some releases reject positive lengths.
            cache.crop(keep-cached)
            if cache.get_seq_length() != keep:
                raise ValueError("Cache does not support exact prefix cropping")
        return remaining

    def append(self, text):
        return self.append_batch([self],[text])[0]

    @staticmethod
    def append_batch(streams, texts):
        """Batch independent appends through a single tokenizer without mixing documents."""
        if len(streams) != len(texts) or len(set(streams)) != len(streams):
            raise ValueError("Expected one text per distinct stream")
        if not streams:
            return []
        tok = streams[0].tokenizer
        plans, chunks = [], []
        for state,text in zip(streams,texts,strict=True):
            if state.tokenizer is not tok:
                raise ValueError("Mixed tokenizers in streaming batch")
            if not isinstance(text,str):
                raise TypeError("Stream content must be Unicode text")
            if not text:
                plans.append(None)
                continue
            buf = state._open + text
            cut = 0
            if tok._stream_anchors:
                for mark in _ANCHOR.finditer(buf):
                    cut = mark.end()
            if cut:
                chunks.append(buf[:cut])
            chunks.append(buf[cut:])
            plans.append((buf,cut))
        encoded = iter(tok.raw_batch(chunks))
        changes = []
        for state,plan in zip(streams,plans,strict=True):
            if plan is None:
                changes.append(TokenDelta(len(state._ids),0,(),0))
                continue
            buf,cut = plan
            left = next(encoded) if cut else []
            right = next(encoded)
            replacement = left + right
            start = state._sealed
            old = state._ids
            common = 0
            while (common < len(replacement) and start+common < len(old)
                   and old[start+common] == replacement[common]):
                common += 1
            keep = start + common
            delta = TokenDelta(keep,len(old)-keep,tuple(replacement[common:]),len(buf))
            old[keep:] = delta.added
            state._sealed = start + len(left)
            state._open = buf[cut:]
            changes.append(delta)
        return changes

    def _segments(self, segments):
        """Each (trusted marker, literal payload) starts at an immutable boundary."""
        controls, texts = [], []
        for marker,text in segments:
            i = self.tokenizer.token_to_id(marker)
            if i is None or i >= 128:
                raise ValueError(f"Unknown control {marker!r}")
            if not isinstance(text,str):
                raise TypeError("Control payload must be Unicode text")
            controls.append(i)
            texts.append(text)
        rows = self.tokenizer.raw_batch(texts)
        added = []
        for i,row in zip(controls,rows,strict=True):
            added.append(i)
            added.extend(row)
        delta = TokenDelta(len(self._ids),0,tuple(added),sum(map(len,texts)))
        self._ids.extend(added)
        self._sealed = len(self._ids)-len(rows[-1])
        self._open = texts[-1]
        return delta

    def control(self, marker):
        """Emit an explicit RAI marker, for example <think>, </think> or <tool_call>."""
        return self._segments([(marker,"")])

    def begin_message(self, role="assistant"):
        if role not in _ROLES:
            raise ValueError("Invalid ChatML role")
        return self._segments([("<|im_start|>",role+"\n")])

    def end_message(self):
        return self._segments([("<|im_end|>","\n")])

    def append_message(self, role, content="", *, reasoning_content="", tool_calls=()):
        """Append a complete RAI chat message. Only the template supplies control IDs."""
        if role not in _ROLES:
            raise ValueError("Invalid ChatML role")
        if not isinstance(content,str) or not isinstance(reasoning_content,str):
            raise TypeError("Message fields must be Unicode text")
        if role != "assistant" and (reasoning_content or tool_calls):
            raise ValueError("Only assistant messages carry reasoning or tool calls")
        head = ("<|im_start|>",role+"\n")
        if role == "tool":
            parts = [head,("<tool_response>","\n"+content+"\n"),("</tool_response>","")]
        elif reasoning_content:
            parts = [head,("<think>","\n"+reasoning_content+"\n"),("</think>","\n"+content)]
        else:
            parts = [(head[0],head[1]+content)]
        for call in tool_calls:
            payload = call.get("function") or call
            body = json.dumps({"name":payload["name"],"arguments":payload["arguments"]},
                              ensure_ascii=False,allow_nan=False)
            parts.extend([("<tool_call>","\n"+body+"\n"),("</tool_call>","")])
        parts.append(("<|im_end|>","\n"))
        return self._segments(parts)
