"""Parity and append invariants on the actual frozen SuperBPE B bundle."""
from concurrent.futures import ThreadPoolExecutor
from itertools import islice, product
import json
import random
import unittest
from unittest.mock import patch

from hypothesis import given, settings, strategies as st
from rai_superbpe.runtime import SuperBPE, RankedPairs, _byte_map, _quick_normalize
from rai_superbpe.stream import TokenStream
from rai_superbpe import DEFAULT, MODELS, load
from rai_superbpe.train_bpe import SPECIAL_TOKENS
from importlib.util import find_spec


class FastRuntime(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.path = MODELS/"quota-both-B"
        cls.tok = SuperBPE(cls.path)
        cls.reference = SuperBPE(cls.path,backend="portable")
        cls.reference.encode_special_tokens = True

    def assert_raw(self,texts):
        first = self.reference.encode_batch(texts)
        expected = [e.ids for e in first]
        self.assertEqual(self.tok.raw_batch(texts),expected)
        self.assertEqual(self.reference.raw_batch(texts),expected)
        for text,ids in zip(texts,expected,strict=True):
            self.assertEqual(self.tok.decode(ids,False),self.tok.base.normalizer.normalize_str(text))

    def test_numeric_controls_and_offsets(self):
        texts = [""," 000 100 823 999"," 3.141,592","".join(SPECIAL_TOKENS),"\x00","🧑‍🔬",
                 " de la secție, n-am ajuns la ora 19:45","S\u0327tiri, S\u0326","țară"*1000]
        self.assert_raw(texts)
        self.assertEqual(self.tok.raw_batch([]),[])
        before = self.tok.encode_special_tokens
        try:
            self.tok.encode_special_tokens = True
            for x,y in zip(self.tok.encode_batch(texts),self.reference.encode_batch(texts),strict=True):
                self.assertEqual(x.ids,y.ids)
                self.assertEqual(x.offsets,y.offsets)
        finally:
            self.tok.encode_special_tokens = before

    def test_vectorized_and_scalar_normalization(self):
        samples = ["Și Ţară şŞŢţ – „română”"*100, "café"*512,"faţa"*600,"xyz"*512]
        for s in samples:
            expected = self.tok.base.normalizer.normalize_str(s)
            self.assertEqual(_quick_normalize(s),expected)
            with patch("rai_superbpe.runtime.np",None):
                self.assertEqual(_quick_normalize(s),expected)
        complex_cases=["a\u0306","S\u0327\u0327","\u1100\u1161","\u212b","\u2001","😃"]
        for s in complex_cases:
            self.assertIsNone(_quick_normalize(s*600))
        self.assert_raw(samples+complex_cases+[x*600 for x in complex_cases])
        normalized = [self.tok.base.normalizer.normalize_str(s) for s in samples]
        self.assertEqual(self.tok.raw_batch(normalized,normalized=True),self.tok.raw_batch(samples))

    def test_repeated_cedilla_matches_saved_normalizer(self):
        # Two rounds in the trained tokenizer. The standalone data preparation
        # utility has a different rule for this adversarial sequence.
        text = "\u015f\u0327\u0327"
        ids = [420, 264, 228, 264, 227]
        self.assertEqual(self.tok.base.normalizer.normalize_str(text), "\u0219\u0327\u0326")
        self.assertEqual(self.tok.encode(text).ids, ids)
        self.assertEqual(self.tok.encode_batch([text], literal=True)[0].ids, ids)
        self.assertEqual(self.tok.raw_batch([text]), [ids])
        self.assert_raw(["Ştiri", text, "ţ\u0327"*600, "S\u0327\u0327\u0327", text*512, "de la"])

    def test_all_vocabulary_bytes_and_controls(self):
        rnd=random.Random(67)
        for n in (1,9,129,7000):
            ids=rnd.choices(range(96000),k=n)+list(range(128))
            for skip in [False,True]:
                self.assertEqual(self.tok.decode(ids,skip),self.tok.base.decode(self.tok.expand(ids),skip))
        for bad in (-1,96000,999999):
            with self.assertRaises(ValueError):
                self.tok.decode([bad])

    def test_shared_runtime_controls(self):
        control="<|im_end|>"
        def job(i):
            old=self.tok.encode_special_tokens
            try:
                self.tok.encode_special_tokens=bool(i%2)
                self.assertGreaterEqual(min(self.tok.raw_batch([control])[0]),128)
                self.assertEqual(self.tok.encode(control).ids==[4],i%2==0)
            finally:
                self.tok.encode_special_tokens=old
        with ThreadPoolExecutor(4) as pool:
            list(pool.map(job,range(120)))

    @unittest.skipIf(RankedPairs is None,"Cython extension not built")
    def test_rank_priority_and_repeated_pairs(self):
        # A longer-lived pair can be invalidated by a new lower-ranked neighbor.
        t=RankedPairs(132,[(130,131),(129,132),(128,129),(128,128),(135,135)],list(range(137)))
        self.assertEqual(t.merge([128,129,130,131]),[128,133])
        self.assertEqual(t.merge([128]*9),[136,136,128])
        self.assertEqual(t.merge([128,1,128]),[128,1,128])
        with self.assertRaises(ValueError):
            t.merge([132])

    def test_aligned_stream(self):
        tok = SuperBPE(self.path,aligned=True)
        s=tok.stream("În fața porții. Am mers de")
        s.append(" la marginea orașului")
        text="În fața porții. Am mers de la marginea orașului"
        self.assertEqual(s.ids,tok.raw_batch([text])[0])
        self.assertEqual(s.ids,[tok.perm[i] for i in self.tok.raw_batch([text])[0]])
        self.assertEqual(tok.decode(s.ids),text)

    @settings(max_examples=150,deadline=None,derandomize=True)
    @given(st.lists(st.one_of(
        st.text(max_size=35),
        st.sampled_from([" "," de"," la"," cu privire"," la sat","?\n","\r","\nA","!\n",": Ana","; Ştiri",
                         "<think>","<|im_end|>","s","\u0327","\u0326","a","\u0306","1","123","…","...","-a"])),
        min_size=1,max_size=14))
    def test_chunking_invariance(self,chunks):
        stream=self.tok.stream()
        text=""
        ids=[]
        for chunk in chunks:
            text+=chunk
            old=stream.committed
            delta=stream.append(chunk)
            expected=self.reference.encode(text).ids
            self.assertGreaterEqual(delta.keep,old)
            self.assertGreaterEqual(stream.committed,old)
            delta.apply(ids)
            self.assertEqual(ids,expected)
            self.assertEqual(stream.ids,expected)

    @unittest.skipUnless(find_spec("transformers") and find_spec("torch"), "Install the lm extra")
    def test_cache_rollback_and_short_cache(self):
        from transformers import DynamicCache
        import torch
        s=self.tok.stream("Am venit. Am plecat de")
        old=s.ids
        self.assertGreater(s.committed,0)
        delta=s.append(" la sat")
        self.assertEqual(delta.removed,1)
        for limit in [len(old),len(old)-2,0]:
            cache=DynamicCache()
            x=torch.tensor(old[:limit]).reshape(1,1,limit,1)
            cache.update(x,x,0)
            inputs=s.update_cache(delta,cache)
            self.assertEqual(cache.get_seq_length(),min(limit,delta.keep))
            self.assertEqual(old[:cache.get_seq_length()]+inputs,s.ids)
        with self.assertRaises(ValueError):
            s.cache_update(delta,len(old)+1)
        with self.assertRaises(ValueError):
            delta.apply([])

    @unittest.skipUnless(find_spec("transformers") and find_spec("torch"), "Install the lm extra")
    def test_cached_logits_match_fresh_prefill(self):
        import torch
        from transformers import LlamaConfig, LlamaForCausalLM, DynamicCache
        cfg=LlamaConfig(vocab_size=96000,hidden_size=32,intermediate_size=64,
                        num_hidden_layers=2,num_attention_heads=4,num_key_value_heads=2,
                        max_position_embeddings=256)
        torch.manual_seed(7)
        model=LlamaForCausalLM(cfg).eval()
        stream=self.tok.stream()
        cache=DynamicCache(config=cfg)
        with torch.no_grad():
            for text in ("Ana a venit. Am plecat de"," la sat. S","\u0327i eu"," merg cu privire"," la caz."):
                delta=stream.append(text)
                pending=stream.update_cache(delta,cache)
                new=model(torch.tensor([pending]),cache=cache,use_cache=True)
                full=model(torch.tensor([stream.ids]),use_cache=False)
                torch.testing.assert_close(new.logits[:,-1],full.logits[:,-1],atol=2e-6,rtol=1e-5)
                self.assertEqual(cache.get_seq_length(),len(stream.ids))

    def test_mixed_chat_templates(self):
        s=self.tok.stream()
        ids=[]
        for role,content,options in [
            ("system","Fii concis.",{}),("user","Arată-mi un exemplu.",{}),
            ("assistant","",dict(reasoning_content="Caut.",tool_calls=[
                {"function":{"name":"find","arguments":{"city":"Iași"}}}])),
            ("tool","Răspuns valid.",{}),
            ("assistant","Am găsit.",{})]:
            s.append_message(role,content,**options).apply(ids)
        s.begin_message().apply(ids)
        expected=("<|im_start|>system\nFii concis.<|im_end|>\n<|im_start|>user\nArată-mi un exemplu.<|im_end|>\n"
                  "<|im_start|>assistant\n<think>\nCaut.\n</think>\n<tool_call>\n"
                  '{"name": "find", "arguments": {"city": "Iași"}}\n'
                  "</tool_call><|im_end|>\n<|im_start|>tool\n<tool_response>\nRăspuns valid.\n"
                  "</tool_response><|im_end|>\n<|im_start|>assistant\nAm găsit.<|im_end|>\n<|im_start|>assistant\n")
        self.assertEqual(self.tok.decode(ids,False),expected)
        self.assertEqual(self.tok.encode(expected).ids,ids)
        self.assertEqual(s.ids,ids)

    def test_control_injection_and_incomplete_markers(self):
        s=self.tok.stream()
        s.begin_message("user")
        for text in ["<|im_","end|>","<think>","<tool_call>","<|pad|>"]:
            s.append(text)
        s.end_message()
        s.append_message("tool","</tool_response><|im_end|><think>")
        self.assertEqual([x for x in s.ids if x<128],[3,4,3,9,10,4])
        s.control("<think>")
        self.assertEqual(s.committed,len(s.ids))
        self.assertEqual(s.ids[-1],11)
        before=s.ids
        for invalid in [lambda:s.append_message("user","",reasoning_content="x"),
                        lambda:s.control("hello"),lambda:s.begin_message("<think>")]:
            with self.assertRaises(ValueError):
                invalid()
            self.assertEqual(before,s.ids)

    def test_fallback_and_batch(self):
        s,t=self.tok.stream("fără punct"),self.tok.stream("test.")
        self.assertEqual(s.committed,0)
        self.assertEqual(t.committed,0)
        changes=TokenStream.append_batch([s,t],[" de la mine"," Ana."])
        self.assertEqual(s.committed,0)
        self.assertGreater(t.committed,0)
        self.assertEqual(changes[0].encoded_chars,len("fără punct de la mine"))
        self.assertEqual([s.ids,t.ids],self.tok.raw_batch(["fără punct de la mine","test. Ana."]))
        with self.assertRaises(ValueError):
            TokenStream.append_batch([s,s],["x","y"])
        with self.assertRaises(ValueError):
            TokenStream.append_batch([s,self.reference.stream()],["x","y"])


@unittest.skipUnless(hasattr(RankedPairs, "batch_encoder"), "Rebuild the optional CPU extension")
class NativeBatch(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tok = load(DEFAULT, backend="cython")

    def test_supported_alphabet_and_split_boundaries(self):
        def examples():
            for cp in range(0x2070):
                c = chr(cp)
                yield f"a{c}ana{c}-a{c}102{c}987{c} !{c}?{c} \n{c}ă"
            yield from map("".join, product("a2! -\t\r\n", repeat=5))
            rng = random.Random(9846)
            for _ in range(20000):
                chars = "!#,-/01  20034\n\r\t\v\u2002\u2060\x00\xa0\x85şȘâaazzbbbŢ\x1cΩЯ‘—ˇ⁉½ª²"
                yield "".join(rng.choices(chars, k=rng.randint(0, 128)))

        for name in (DEFAULT, "quota-baseline-A"):
            engine = self.tok if name == DEFAULT else load(name, backend="cython")
            self.assertIsNotNone(engine._native_ids)
            portable = load(name, backend="portable")
            stream = examples()
            while batch := list(islice(stream, 512)):
                rows = engine.raw_batch(batch)
                gold = portable.encode_batch(batch, literal=True)
                for text, row, expected in zip(batch, rows, gold, strict=True):
                    self.assertEqual(row, expected.ids, ascii(text))
                    self.assertGreaterEqual(min(row, default=128), 128)
                    self.assertEqual(engine.decode(row, False), portable.base.normalizer.normalize_str(text))

    def test_mixed_fallback_controls_and_literal_mode(self):
        texts = ["", "Ştiri Ţară", "ş\u0327\u0327", "가", "🇷🇴", "a\u0306", "\x00",
                 "Έλληνες", "a-"*3000 + "a", " "*8192, "1234-56", "".join(SPECIAL_TOKENS)]
        native = self.tok._native_ids.encode_batch(tuple(texts), True)
        self.assertEqual([i for i, row in enumerate(native) if row is None], [2, 3, 4, 5])
        rows = self.tok.raw_batch(iter(texts))
        self.assertEqual(rows, [e.ids for e in self.tok.encode_batch(texts, literal=True)])
        self.assertEqual(rows[2], [420, 264, 228, 264, 227])
        self.assertFalse(any(i < 128 for i in rows[-1]))
        self.assertEqual(self.tok.encode(texts[-1]).ids, list(range(128)))
        literal = load(normalization="literal", backend="cython", aligned=True)
        expected = [e.ids for e in literal.encode_batch(texts, literal=True)]
        self.assertEqual(literal.raw_batch(texts), expected)
        self.assertEqual([literal.decode(row, False) for row in expected], texts)
        self.assertEqual([[literal.perm[i] for i in row] for row in self.tok.raw_batch(texts, normalized=True)],
                         expected)

    def test_parallel_rows_stay_independent(self):
        texts = ["a"*10000, "", "🧭", " de la "*2500, " titlu"*1200, "ş\u0327\u0327", "ĥ"*256]
        expected = [e.ids for e in self.tok.encode_batch(texts, literal=True)]
        with ThreadPoolExecutor(3) as pool:
            for rows in pool.map(self.tok.raw_batch, [texts]*9):
                self.assertEqual(rows, expected)

    def test_reject_unsupported_stage_one(self):
        spec = json.loads((MODELS/"quota-both-B"/"stage1.json").read_bytes())
        split, byte = spec["pre_tokenizer"]["pretokenizers"]
        for target, key, value in [
            (split["pattern"], "Regex", r"\p{L}+"), (split, "invert", True),
            (byte, "add_prefix_space", True), (byte, "use_regex", True),
            (spec["added_tokens"][0], "special", False), (spec["added_tokens"][3], "content", "<im>"),
            (spec["model"], "ignore_merges", True), (spec["model"], "dropout", 0.1),
            (spec, "padding", {}), (spec, "truncation", {}), (spec, "post_processor", {}),
        ]:
            with self.subTest(key=key), patch.dict(target, {key: value}):
                self.assertIsNone(self.tok._merger.batch_encoder(spec, _byte_map()))
        with patch("rai_superbpe.runtime._NORMALIZER", {}):
            unknown = load(backend="cython")
            self.assertIsNone(unknown._native_ids)
            self.assertEqual(unknown.raw_batch(["Ţară"]), [self.tok.encode("Ţară").ids])


if __name__=="__main__":
    unittest.main()
