#!/usr/bin/env python3
"""Unit tests for tools/api_check/hf_tokenizer_check.py across tokenizers 0.x and 1.x APIs."""

from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
import sys
import types
import unittest
from unittest import mock

TOOL = Path(__file__).resolve().parents[1] / "api_check" / "hf_tokenizer_check.py"


def load_module(fake_tokenizer_cls):
    fake_pkg = types.ModuleType("tokenizers")
    fake_pkg.Tokenizer = fake_tokenizer_cls
    spec = spec_from_file_location("hf_tokenizer_check_under_test", TOOL)
    mod = module_from_spec(spec)
    with mock.patch.dict(sys.modules, {"tokenizers": fake_pkg}):
        spec.loader.exec_module(mod)
    return mod


class _Encoded:
    def __init__(self, ids):
        self.ids = ids


class _LegacyTokenizer:
    """tokenizers < 1.0: from_file returns an object with encode/decode and no compile()."""

    loaded = []

    @classmethod
    def from_file(cls, path):
        cls.loaded.append(path)
        return cls()

    def encode(self, text, add_special_tokens=False):
        assert add_special_tokens is False
        return _Encoded([ord(c) for c in text])

    def decode(self, ids, skip_special_tokens=False):
        assert skip_special_tokens is False
        return "".join(chr(i) for i in ids)


class _CompiledTokenizer:
    def encode(self, text, add_special_tokens=False):
        assert add_special_tokens is False
        return _Encoded([ord(c) for c in text])

    def decode(self, ids, skip_special_tokens=False):
        assert skip_special_tokens is False
        return "".join(chr(i) for i in ids)


class _V1Description:
    """tokenizers >= 1.0: from_file returns a description with compile(), without encode/decode."""

    loaded = []
    compiled = 0

    @classmethod
    def from_file(cls, path):
        cls.loaded.append(path)
        return cls()

    def compile(self):
        type(self).compiled += 1
        return _CompiledTokenizer()


class HfTokenizerCheckTests(unittest.TestCase):
    def test_v0_tokenizer_without_compile_is_used_directly(self):
        _LegacyTokenizer.loaded = []
        mod = load_module(_LegacyTokenizer)
        ref = mod.reference("/models/demo")
        self.assertIsInstance(ref, _LegacyTokenizer)
        self.assertEqual(_LegacyTokenizer.loaded, ["/models/demo/tokenizer.json"])
        self.assertEqual(ref.encode("Hi", add_special_tokens=False).ids, [72, 105])
        self.assertEqual(ref.decode([72, 105], skip_special_tokens=False), "Hi")

    def test_v1_tokenizer_description_is_compiled_before_encode_and_decode(self):
        _V1Description.loaded = []
        _V1Description.compiled = 0
        mod = load_module(_V1Description)
        self.assertFalse(hasattr(_V1Description(), "encode"))
        ref = mod.reference("/models/v1")
        self.assertIsInstance(ref, _CompiledTokenizer)
        self.assertEqual(_V1Description.loaded, ["/models/v1/tokenizer.json"])
        self.assertEqual(_V1Description.compiled, 1)

        def fake_engine(binary, model_dir, text):
            return [ord(c) for c in text], text

        with mock.patch.object(mod, "engine", side_effect=fake_engine), mock.patch.object(
            sys, "argv", ["hf_tokenizer_check.py", "--gaudium", "/bin/gaudium", "/models/v1"]
        ):
            rc = mod.main()
        self.assertEqual(rc, 0)
        self.assertEqual(_V1Description.compiled, 2)

    def test_rust_debug_string_decodes_escapes_and_unicode(self):
        mod = load_module(_V1Description)
        self.assertEqual(
            mod.rust_debug_string(r'"line1\nline2\t\"quote\"\u{1f600}"'),
            'line1\nline2\t"quote"\U0001f600',
        )


if __name__ == "__main__":
    unittest.main()
