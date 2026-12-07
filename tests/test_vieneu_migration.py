import json
import os
import sys
import tempfile
import unittest

import torch

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from vieneu_studio.mcp import core as mcp_core
from vieneu_studio.models.config import VieNeuGenerationConfig, VoiceClonePrompt
from vieneu_studio.utils.colab_client import (
    DEFAULT_SAMPLE_RATE,
    EXPECTED_SERVER_VERSION,
    get_colab_batch_size,
    inject_hf_token_into_script,
)
from vieneu_studio.utils.non_verbal import (
    DEFAULT_PRONUNCIATION_LEXICON,
    NATIVE_NON_VERBAL_TAGS,
    insert_soft_breath_commas_vi,
    migrate_legacy_user_data,
    normalize_script_tags,
    preprocess_script_for_tts,
)
from vieneu_studio.utils.voice_utils import (
    BUILT_IN_VIENEU_PRESETS,
    DEFAULT_VIENEU_PRESET_ID,
    blend_prompts,
    filter_clone_metadata_instruct,
    format_preset_display_name,
    is_legacy_omnivoice_prompt,
    is_preset_voice,
    is_vieneu_voice_prompt,
    make_preset_prompt_ref,
    parse_preset_voice_id,
)


class TestVietnameseNonVerbalAndProsodyFix(unittest.TestCase):
    def test_tru_khi_and_khi_conjunctions_never_split_with_comma(self):
        long_sentences = [
            "Arsenal vẫn sẽ giữ vững ngôi đầu bảng xếp hạng giải Ngoại Hạng Anh mùa này trừ khi đối thủ cạnh tranh trực tiếp tạo nên cú sốc ở vòng cuối",
            "Trận derby rực lửa tại Bắc London đã diễn ra vô cùng kịch tính ngay từ khi tiếng còi khai cuộc của trọng tài chính vừa vang lên trên sân",
            "Huấn luyện viên trưởng đã quyết định thay đổi sơ đồ chiến thuật ngay khi hiệp hai vừa bắt đầu để tạo ra sức ép lớn hơn lên hàng phòng ngự",
        ]
        for sentence in long_sentences:
            result = insert_soft_breath_commas_vi(sentence, min_words=20, min_side_words=6)
            lowered = result.lower()
            self.assertNotIn("trừ, khi", lowered)
            self.assertNotIn("từ, khi", lowered)
            self.assertNotIn("ngay, khi", lowered)

    def test_lexicon_keeps_english_football_names_unhacked(self):
        unhacked_terms = [
            "Derby",
            "AC Milan",
            "LPBank",
            "Football Insider",
            "VAR",
            "Schalke 04",
            "Schalke",
            "Gtech",
            "Lecce",
            "Maresca",
            "Simeone",
            "Tchouameni",
            "Lamine Yamal",
            "Pedro Porro",
            "Raphinha",
            "Kylian Mbappe",
            "Yaya Toure",
            "McTominay",
            "Bournemouth",
        ]
        for term in unhacked_terms:
            self.assertNotIn(term, DEFAULT_PRONUNCIATION_LEXICON)

        audited_terms = (
            "HLV", "CLB", "ĐTQG", "ĐTVN", "euro",
            "Declan Rice", "The Telegraph", "The Sun on Sunday", "The Sun",
        )
        for required_key in audited_terms:
            self.assertIn(required_key, DEFAULT_PRONUNCIATION_LEXICON)

        lex_path = os.path.join(PROJECT_ROOT, "user_data", "vieneu", "pronunciation_lexicon.json")
        with open(lex_path, "r", encoding="utf-8") as f:
            disk_lex = json.load(f)
        for term in unhacked_terms:
            self.assertNotIn(term, disk_lex)
        for required_key in audited_terms:
            self.assertIn(required_key, disk_lex)

    def test_preprocess_script_preserves_english_teams_and_normalizes_scores(self):
        sample = (
            "HLV Arsenal chia sẻ sau trận hòa Tottenham 1-1 ngày 07/12 tại Premier League; "
            "Dortmund thắng Schalke 04 trên sân Gtech còn Javier Tebas khen Lamine Yamal và Pedro Porro trên The Sun on Sunday."
        )
        processed = preprocess_script_for_tts(sample, language="Vietnamese")
        self.assertIn("huấn luyện viên", processed)
        self.assertIn("Arsenal", processed)
        self.assertIn("Tottenham", processed)
        self.assertIn("Premier League", processed)
        self.assertIn("Schalke", processed)
        self.assertIn("Gtech", processed)
        self.assertIn("Javier Tebas", processed)
        self.assertIn("Lamine Yamal", processed)
        self.assertIn("Pedro Porro", processed)
        self.assertIn("<en>The Sun on Sunday</en>", processed)
        self.assertNotIn("Ha-vi-ê", processed)
        self.assertNotIn("San-cơ", processed)
        self.assertNotIn("San cơ", processed)
        self.assertNotIn("La min Gia man", processed)
        self.assertNotIn("Pết rô Pô rô", processed)

    def test_normalize_script_tags_for_vieneu_native_set(self):
        self.assertEqual(set(NATIVE_NON_VERBAL_TAGS.keys()), {"[cười]", "[thở dài]", "[hắng giọng]"})
        raw = (
            "Thật khó tin [laugh]! "
            "Cơ hội trôi qua [sigh] "
            "[clear-throat] Điểm tin mới [pause:0.5s] "
            "[question-ah] [surprise-wa] [confirmation-en] [dissatisfaction-hnn] kết thúc."
        )
        cleaned = normalize_script_tags(raw)
        self.assertIn("[cười]", cleaned)
        self.assertIn("[thở dài]", cleaned)
        self.assertIn("[hắng giọng]", cleaned)
        self.assertIn("[pause:0.5s]", cleaned)
        self.assertNotIn("[question-ah]", cleaned)
        self.assertNotIn("[surprise-wa]", cleaned)
        self.assertNotIn("[confirmation-en]", cleaned)
        self.assertNotIn("[dissatisfaction-hnn]", cleaned)

    def test_migrate_legacy_user_data_non_destructive(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            legacy_voices = os.path.join(tmpdir, "user_data", "omnivoice", "voices")
            target_dir = os.path.join(tmpdir, "user_data", "vieneu")
            os.makedirs(legacy_voices, exist_ok=True)
            os.makedirs(target_dir, exist_ok=True)

            # Pre-existing target file must NOT be overwritten
            with open(os.path.join(tmpdir, "user_data", "omnivoice", "config.json"), "w", encoding="utf-8") as f:
                json.dump({"temperature": 0.5}, f)
            with open(os.path.join(target_dir, "config.json"), "w", encoding="utf-8") as f:
                json.dump({"temperature": 0.8}, f)

            # Missing custom file should be copied safely
            sample_pt = os.path.join(legacy_voices, "duy_phong.pt")
            with open(sample_pt, "wb") as f:
                f.write(b"dummy-pt-bytes")

            copied = migrate_legacy_user_data(base_dir=tmpdir)
            self.assertEqual(copied, 1)
            self.assertTrue(os.path.exists(os.path.join(target_dir, "voices", "duy_phong.pt")))
            with open(os.path.join(target_dir, "config.json"), "r", encoding="utf-8") as f:
                cfg = json.load(f)
            self.assertEqual(cfg["temperature"], 0.8)


class TestVieNeuVoiceUtilsAndCompatibility(unittest.TestCase):
    def test_builtin_presets_and_helpers(self):
        self.assertEqual(len(BUILT_IN_VIENEU_PRESETS), 23)
        self.assertEqual(DEFAULT_VIENEU_PRESET_ID, "Minh Đức")

        display = format_preset_display_name("Minh Đức")
        self.assertTrue(display.startswith("[Preset] "))
        self.assertTrue(is_preset_voice(display))
        self.assertTrue(is_preset_voice("preset:Minh Đức"))
        self.assertEqual(parse_preset_voice_id(display), "Minh Đức")
        self.assertEqual(parse_preset_voice_id("preset:Minh Đức"), "Minh Đức")
        self.assertEqual(make_preset_prompt_ref(display), "preset:Minh Đức")

    def test_vieneu_prompt_vs_legacy_omnivoice_detection(self):
        self.assertIn("omnivoice.models.omnivoice", sys.modules)
        self.assertEqual(VoiceClonePrompt.__module__, "omnivoice.models.omnivoice")

        vieneu_prompt = {
            "format": "vieneu_v3_voice",
            "speaker_emb": torch.zeros(256, dtype=torch.float32),
            "codes": None,
            "ref_text": "Xin chào các bạn.",
        }
        legacy_prompt = VoiceClonePrompt(
            ref_audio_tokens=torch.zeros(1, 8, 50, dtype=torch.long),
            ref_text="Old sample",
            ref_rms=0.1,
        )
        self.assertTrue(is_vieneu_voice_prompt(vieneu_prompt))
        self.assertFalse(is_legacy_omnivoice_prompt(vieneu_prompt))

        self.assertTrue(is_legacy_omnivoice_prompt(legacy_prompt))
        self.assertFalse(is_vieneu_voice_prompt(legacy_prompt))

    def test_blend_prompts_vieneu_and_legacy(self):
        p_a = {
            "format": "vieneu_v3_voice",
            "speaker_emb": torch.tensor([1.0, 0.0, 0.0, 0.0], dtype=torch.float32),
            "codes": None,
            "ref_text": "Voice A",
            "ref_rms": 0.1,
        }
        p_b = {
            "format": "vieneu_v3_voice",
            "speaker_emb": torch.tensor([0.0, 1.0, 0.0, 0.0], dtype=torch.float32),
            "codes": None,
            "ref_text": "Voice B",
            "ref_rms": 0.1,
        }
        blended = blend_prompts(p_a, p_b, ratio_a=0.7)
        self.assertTrue(is_vieneu_voice_prompt(blended))
        self.assertEqual(blended["speaker_emb"].shape, (4,))
        self.assertGreater(float(blended["speaker_emb"][0]), float(blended["speaker_emb"][1]))

        leg_a = VoiceClonePrompt(ref_audio_tokens=torch.zeros(1, 8, 10), ref_text="A")
        leg_b = VoiceClonePrompt(ref_audio_tokens=torch.ones(1, 8, 10), ref_text="B")
        leg_blended = blend_prompts(leg_a, leg_b, ratio_a=0.5)
        self.assertIsInstance(leg_blended, VoiceClonePrompt)

    def test_filter_clone_metadata_instruct(self):
        self.assertIsInstance(filter_clone_metadata_instruct("Sôi nổi, bản tin thể thao"), str)


class TestMCPAndConfig48kHzContract(unittest.TestCase):
    def test_48khz_and_vieneu_config_defaults(self):
        self.assertEqual(DEFAULT_SAMPLE_RATE, 48000)
        cfg = VieNeuGenerationConfig()
        self.assertAlmostEqual(cfg.temperature, 0.80, places=2)
        self.assertAlmostEqual(cfg.top_p, 0.95, places=2)
        self.assertEqual(cfg.top_k, 25)
        self.assertAlmostEqual(cfg.repetition_penalty, 1.20, places=2)
        self.assertTrue(cfg.use_ref_codes)
        self.assertTrue(cfg.denoise)

    def test_mcp_list_voices_and_non_verbal_library(self):
        voices_res = mcp_core.api_list_voices()
        self.assertGreaterEqual(voices_res["total_voices"], 23)
        self.assertEqual(voices_res["total_voices"], voices_res["total_count"])
        presets = [v for v in voices_res["voices"] if v.get("is_preset")]
        self.assertEqual(len(presets), 23)
        self.assertTrue(all(v.get("sample_rate") == 48000 for v in presets))

        lib_res = mcp_core.api_get_non_verbal_library()
        self.assertEqual(lib_res["engine"], "vieneu-v3-turbo")
        native_tags = lib_res["native_tags"]
        if isinstance(native_tags, dict):
            keys = set(native_tags.keys())
        else:
            keys = {item["tag"] if isinstance(item, dict) else item for item in native_tags}
        self.assertEqual(keys, {"[cười]", "[thở dài]", "[hắng giọng]"})

        status_res = mcp_core.api_get_system_status()
        self.assertEqual(status_res["engine"], "vieneu-v3-turbo")
        self.assertEqual(status_res["effective_batch_size"], 64)
        self.assertEqual(get_colab_batch_size(), 64)
        self.assertEqual(EXPECTED_SERVER_VERSION, "2026.12.07-vieneu-v3-turbo-v5")
        for srv_p in (
            "colab/colab_run_script.py",
            "colab/colab_server.py",
            "colab/kaggle_t4x2_server.py",
            "colab/VieNeu_Colab_Server.ipynb",
            "colab/VieNeu_Kaggle_T4x2_Server.ipynb",
        ):
            with open(os.path.join(PROJECT_ROOT, srv_p), "r", encoding="utf-8") as f:
                srv_raw = f.read()
            self.assertIn("2026.12.07-vieneu-v3-turbo-v5", srv_raw)
            self.assertIn("_SPORTS_EN_IPA_DICT", srv_raw)
            self.assertIn("_prepare_text_and_phonemes", srv_raw)
            self.assertIn("espeak-ng", srv_raw)

    def test_inject_hf_token_into_script_preserves_git_clean_defaults(self):
        with open(os.path.join(PROJECT_ROOT, "user_data", "vieneu", "config.example.json"), "r", encoding="utf-8") as f:
            example_cfg = json.load(f)
        self.assertEqual(example_cfg.get("hf_token"), "")

        sample = 'HF_TOKEN = "" #@param {type:"string"}\nMODEL_CHOICE = "x"\n'
        injected = inject_hf_token_into_script(sample, hf_token="hf_testToken123456")
        self.assertIn('HF_TOKEN = "hf_testToken123456" #@param {type:"string"}', injected)
        self.assertNotIn('HF_TOKEN = ""', injected)

        # Ensure tracked server scripts stay secret-free on disk
        for rel_p in ("colab/colab_run_script.py", "colab/colab_server.py", "colab/kaggle_t4x2_server.py"):
            with open(os.path.join(PROJECT_ROOT, rel_p), "r", encoding="utf-8") as f:
                raw_srv = f.read()
            self.assertRegex(raw_srv, r'^HF_TOKEN\s*=\s*""')

    def test_mcp_parse_srt_content_produces_start_end_attributes(self):
        srt_text = (
            "1\n"
            "00:00:00,000 --> 00:00:02,500\n"
            "Arsenal hòa Tottenham 1-1.\n\n"
            "2\n"
            "00:00:03,000 --> 00:00:05,500\n"
            "Trận derby kịch tính.\n"
        )
        blocks = mcp_core.parse_srt_content(srt_text)
        self.assertEqual(len(blocks), 2)
        self.assertEqual(blocks[0].index, 1)
        self.assertAlmostEqual(blocks[0].start, 0.0, places=2)
        self.assertAlmostEqual(blocks[0].end, 2.5, places=2)
        self.assertEqual(blocks[1].text, "Trận derby kịch tính.")

    def test_mcp_resolve_voice_accepts_preset_and_rejects_legacy_pt(self):
        prompt_ref, pid, err = mcp_core._resolve_voice_prompt_for_mcp("preset:Minh Đức", allow_preset=True)
        self.assertIsNone(err)
        self.assertEqual(pid, "Minh Đức")
        self.assertEqual(prompt_ref, "preset:Minh Đức")

        with tempfile.TemporaryDirectory() as tmpdir:
            legacy_obj = VoiceClonePrompt(
                ref_audio_tokens=torch.zeros(1, 8, 24, dtype=torch.long),
                ref_text="Old 24kHz OmniVoice",
                ref_rms=0.1,
            )
            torch.save(legacy_obj, os.path.join(tmpdir, "legacy_24k.pt"))
            p_res, pid_res, err_res = mcp_core._resolve_voice_prompt_for_mcp("legacy_24k", voices_dir=tmpdir)
            self.assertIsNone(p_res)
            self.assertEqual(pid_res, "")
            self.assertIn("24kHz", err_res)


if __name__ == "__main__":
    unittest.main()
