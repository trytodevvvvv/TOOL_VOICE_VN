import json
import os
import sys
import tempfile
import unittest
from unittest.mock import MagicMock, patch

import numpy as np
import soundfile as sf

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from PySide6.QtWidgets import QApplication, QGridLayout

from vieneu_studio.gui import styles
from vieneu_studio.gui.dialogs.about_dialog import AboutDialog
from vieneu_studio.gui.dialogs.create_voice_dialog import CreateVoiceDialog
from vieneu_studio.gui.dialogs.settings_dialog import SettingsDialog
from vieneu_studio.gui.styles import LiquidMessageBox, get_theme_stylesheet
from vieneu_studio.gui.widgets.studio_combo_box import StudioComboBox
from vieneu_studio.gui.workflow_widget import WorkflowWidget
from vieneu_studio.models.config import VieNeuGenerationConfig
from vieneu_studio.utils.colab_client import (
    ColabClient,
    DEFAULT_SAMPLE_RATE,
    EXPECTED_SERVER_VERSION,
    format_colab_http_error,
    get_colab_batch_size,
    inject_hf_token_into_script,
    load_colab_run_script,
    load_kaggle_run_script,
)
from vieneu_studio.utils.text import chunk_text_punctuation
from vieneu_studio.utils.voice_utils import VIENEU_SAMPLING_PRESETS
from vieneu_studio.workers.multi_speaker_workers import MultiSpeakerStudioWorker
from vieneu_studio.workers.voice_create_workers import VoicePrepareWorker


def _ensure_qapp():
    return QApplication.instance() or QApplication(sys.argv)


class TestMultiSpeakerStudioScriptParser(unittest.TestCase):
    def test_parse_hash_tags_and_continuation(self):
        script = (
            "#1 Xin chào quý vị khán giả.\n"
            "Đây vẫn là lời dẫn của nhân vật một.\n"
            "#2 Trận derby Bắc London hôm nay cực kỳ căng thẳng!\n"
        )
        segments = MultiSpeakerStudioWorker.parse_script(script)
        self.assertEqual(len(segments), 3)
        self.assertEqual(segments[0]["speaker_id"], 1)
        self.assertEqual(segments[0]["turn_idx"], 1)
        self.assertEqual(segments[1]["speaker_id"], 1)
        self.assertEqual(segments[1]["turn_idx"], 2)
        self.assertEqual(segments[2]["speaker_id"], 2)
        self.assertEqual(segments[2]["turn_idx"], 1)

    def test_parse_bracket_and_colon_formats(self):
        script = (
            "[Speaker 1] Mở đầu bản tin.\n"
            "[2] Phân tích chiến thuật.\n"
            "Speaker 3: Chốt hạ tỷ số.\n"
            "1: Quay lại MC.\n"
        )
        segments = MultiSpeakerStudioWorker.parse_script(script)
        self.assertEqual([s["speaker_id"] for s in segments], [1, 2, 3, 1])
        self.assertEqual(segments[0]["text"], "Mở đầu bản tin.")
        self.assertEqual(segments[2]["text"], "Chốt hạ tỷ số.")

    def test_empty_script_returns_empty_list(self):
        self.assertEqual(MultiSpeakerStudioWorker.parse_script("   \n\n "), [])


class TestMultiSpeakerStudioWorker(unittest.TestCase):
    def test_worker_synthesizes_preset_voices_at_48khz(self):
        _ensure_qapp()
        with tempfile.TemporaryDirectory() as tmpdir:
            mock_client = MagicMock()
            mock_client.last_batch_qa_warnings = []
            mock_client.get_effective_batch_size.return_value = 64
            mock_client.generate_studio_batch.return_value = [
                (np.ones(4800, dtype=np.float32) * 0.05, 48000),
                (np.ones(4800, dtype=np.float32) * -0.05, 48000),
            ]
            roster = [
                {
                    "id": 1,
                    "name": "MC Minh Đức",
                    "voice": "[Preset] Minh Đức (Nam · Bắc)",
                    "voice_path": "preset:Minh Đức",
                    "speed": 1.0,
                    "instruct": "",
                },
                {
                    "id": 2,
                    "name": "BTV Mai Anh",
                    "voice": "[Preset] Mai Anh (Nữ · Bắc)",
                    "voice_path": "preset:Mai Anh",
                    "speed": 1.05,
                    "instruct": "",
                },
            ]
            script = "#1 Arsenal hòa Tottenham 1-1.\n#2 Một kết quả đầy kịch tính.\n"
            worker = MultiSpeakerStudioWorker(
                text=script,
                roster=roster,
                output_dir=tmpdir,
                naming_format="name_turn",
                merge_full=True,
                pause_duration=0.3,
                kwargs={
                    "language": "Vietnamese",
                    "generation_config": VieNeuGenerationConfig(),
                },
                colab_client=mock_client,
            )
            results = []
            worker.finished.connect(lambda files, master, err: results.append((files, master, err)))
            worker.run()

            self.assertEqual(len(results), 1)
            gen_files, master_path, err = results[0]
            self.assertEqual(err, "")
            self.assertEqual(len(gen_files), 2)
            self.assertTrue(os.path.exists(master_path))
            self.assertEqual(sf.info(master_path).samplerate, 48000)

    def test_worker_missing_roster_id_emits_error(self):
        _ensure_qapp()
        with tempfile.TemporaryDirectory() as tmpdir:
            worker = MultiSpeakerStudioWorker(
                text="#9 Nhân vật không tồn tại.",
                roster=[{"id": 1, "name": "Minh Đức", "voice_path": "preset:Minh Đức", "voice": "Minh Đức"}],
                output_dir=tmpdir,
                naming_format="name_turn",
                merge_full=False,
                pause_duration=0.3,
                kwargs={},
                colab_client=MagicMock(),
            )
            results = []
            worker.finished.connect(lambda files, master, err: results.append((files, master, err)))
            worker.run()
            self.assertEqual(len(results), 1)
            self.assertIn("#9", results[0][2])


class TestVieNeuWorkflowUI(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._orig_cwd = os.getcwd()
        os.chdir(PROJECT_ROOT)
        cls.app = _ensure_qapp()
        cls.wf = WorkflowWidget(1, "TestVieNeuWF", None)

    @classmethod
    def tearDownClass(cls):
        cls.wf.close()
        cls.wf.deleteLater()
        os.chdir(cls._orig_cwd)

    def test_four_tabs_and_lazy_build(self):
        self.assertEqual(self.wf.tabs.count(), 4)
        self.wf.ensure_tab_built(1)
        self.wf.ensure_tab_built(2)
        self.wf.ensure_tab_built(3)
        self.assertTrue(all(idx in self.wf._built_tabs for idx in (0, 1, 2, 3)))

    def test_anti_clipping_layouts_across_tabs(self):
        # Voice Clone tab: 2 columns x 3 rows switches grid, full-width Row 2 naming row, non-clipped Stop button
        self.assertIsInstance(self.wf.top_switches_grid, QGridLayout)
        for i in range(self.wf.top_switches_grid.count()):
            _r, col, _rs, cs = self.wf.top_switches_grid.getItemPosition(i)
            self.assertLessEqual(col + cs, 2)
        self.assertTrue(hasattr(self.wf, "clone_naming_row_widget"))
        self.assertGreaterEqual(self.wf.btn_stop.minimumWidth(), 90)
        self.assertEqual(self.wf.chk_use_ref_codes.text(), "Use Ref Codes")
        self.assertEqual(self.wf.chk_preprocess.text(), "Preprocess")
        self.assertEqual(self.wf.chk_postprocess.text(), "Postprocess")
        self.assertEqual(self.wf.chk_auto_qa.text(), "Auto-QA")

        # Voice SRT tab: 2x2 switches grid + min width Stop button
        self.wf.ensure_tab_built(1)
        self.assertIsInstance(self.wf.srt_switches_grid, QGridLayout)
        self.assertGreaterEqual(self.wf.btn_srt_stop.minimumWidth(), 90)

        # Multi-speaker Podcast tab: 2x2 switches grid + min width Stop button
        self.wf.ensure_tab_built(2)
        self.assertIsInstance(self.wf.multi_switches_grid, QGridLayout)
        self.assertGreaterEqual(self.wf.btn_multi_stop.minimumWidth(), 90)

    def test_vieneu_clone_sliders_and_sampling_presets(self):
        self.assertEqual(self.wf.slider_temp.value(), 80)
        self.assertEqual(self.wf.lbl_temp.text(), "0.80")
        self.assertEqual(self.wf.slider_top_p.value(), 95)
        self.assertEqual(self.wf.lbl_top_p.text(), "0.95")
        self.assertEqual(self.wf.slider_top_k.value(), 25)
        self.assertEqual(self.wf.lbl_top_k.text(), "25")
        self.assertEqual(self.wf.slider_rep_penalty.value(), 120)
        self.assertEqual(self.wf.lbl_rep_penalty.text(), "1.20")
        self.assertEqual(self.wf.slider_speed.value(), 100)

        for key in ("football_news", "storytelling", "expressive", "documentary"):
            self.assertIn(key, VIENEU_SAMPLING_PRESETS)

        if hasattr(self.wf, "cb_prosody_preset"):
            for mode in ("football_news", "storytelling", "expressive", "documentary"):
                idx = self.wf.cb_prosody_preset.findData(mode)
                if idx >= 0:
                    self.wf.cb_prosody_preset.setCurrentIndex(idx)
                    self.wf._on_prosody_preset_changed()
                    cfg = VIENEU_SAMPLING_PRESETS[mode]
                    self.assertEqual(self.wf.slider_temp.value(), int(round(cfg["temperature"] * 100)))
                    self.assertEqual(self.wf.slider_top_p.value(), int(round(cfg["top_p"] * 100)))
                    self.assertEqual(self.wf.slider_top_k.value(), int(cfg["top_k"]))

    def test_build_clone_synthesis_kwargs_returns_vieneu_config(self):
        self.wf.slider_temp.setValue(82)
        self.wf.slider_top_p.setValue(93)
        self.wf.slider_top_k.setValue(28)
        self.wf.slider_rep_penalty.setValue(118)
        self.wf.slider_speed.setValue(105)
        kwargs = self.wf._build_clone_synthesis_kwargs("user_data/vieneu/voices", "[Preset] Minh Đức")
        gen_cfg = kwargs["generation_config"]
        self.assertIsInstance(gen_cfg, VieNeuGenerationConfig)
        self.assertAlmostEqual(gen_cfg.temperature, 0.82, places=2)
        self.assertAlmostEqual(gen_cfg.top_p, 0.93, places=2)
        self.assertEqual(gen_cfg.top_k, 28)
        self.assertAlmostEqual(gen_cfg.repetition_penalty, 1.18, places=2)
        self.assertAlmostEqual(kwargs.get("speed", 1.0), 1.05, places=2)

    def test_srt_and_podcast_vieneu_sliders(self):
        self.wf.ensure_tab_built(1)
        self.wf.ensure_tab_built(2)
        self.assertEqual(self.wf.slider_srt_temp.value(), 80)
        self.assertEqual(self.wf.slider_srt_speed.value(), 100)
        self.assertEqual(self.wf.slider_srt_top_p.value(), 95)
        self.assertEqual(self.wf.slider_srt_top_k.value(), 25)
        self.assertEqual(self.wf.slider_srt_rep_penalty.value(), 120)

        self.assertEqual(self.wf.slider_multi_pause.value(), 4)
        self.assertEqual(self.wf.slider_multi_temp.value(), 80)
        self.assertEqual(self.wf.slider_multi_speed.value(), 100)
        self.assertEqual(self.wf.slider_multi_top_p.value(), 95)
        self.assertEqual(self.wf.slider_multi_top_k.value(), 25)
        self.assertEqual(self.wf.slider_multi_rep_penalty.value(), 120)

    def test_studio_roster_and_splitters(self):
        self.wf.ensure_tab_built(3)
        self.assertGreaterEqual(self.wf.table_studio_roster.rowCount(), 3)
        self.assertIsInstance(self.wf.table_studio_roster.cellWidget(0, 1), StudioComboBox)
        self.assertIsInstance(self.wf.table_studio_roster.cellWidget(0, 2), StudioComboBox)
        self.assertIsInstance(self.wf.table_studio_roster.cellWidget(0, 3), StudioComboBox)
        self.assertTrue(hasattr(self.wf, "studio_splitter"))
        self.assertTrue(hasattr(self.wf, "studio_right_splitter"))

    def test_to_dict_from_dict_roundtrip(self):
        self.wf.slider_temp.setValue(74)
        self.wf.slider_top_p.setValue(91)
        self.wf.slider_top_k.setValue(22)
        self.wf.slider_rep_penalty.setValue(116)
        self.wf.slider_speed.setValue(108)
        payload = self.wf.to_dict()

        wf2 = WorkflowWidget(2, "RestoredWF", None)
        try:
            wf2.from_dict(payload)
            self.assertEqual(wf2.slider_temp.value(), 74)
            self.assertEqual(wf2.slider_top_p.value(), 91)
            self.assertEqual(wf2.slider_top_k.value(), 22)
            self.assertEqual(wf2.slider_rep_penalty.value(), 116)
            self.assertEqual(wf2.slider_speed.value(), 108)
            self.assertEqual(wf2.cb_prosody_preset.currentData(), "custom")

            news_cfg = VIENEU_SAMPLING_PRESETS["football_news"]
            wf2.from_dict({
                "temperature": news_cfg["temperature"],
                "top_p": news_cfg["top_p"],
                "top_k": news_cfg["top_k"],
                "repetition_penalty": news_cfg["repetition_penalty"],
            })
            self.assertEqual(wf2.cb_prosody_preset.currentData(), "football_news")
        finally:
            wf2.close()
            wf2.deleteLater()

    def test_clone_split_merge_mutual_exclusion(self):
        self.wf._on_clone_split_toggled(True)
        self.assertFalse(self.wf.chk_clone_merge.isChecked())
        self.wf._on_clone_merge_toggled(True)
        self.assertFalse(self.wf.chk_clone_split.isChecked())

    def test_controls_enable_disable_toggle(self):
        self.wf.set_controls_enabled(False)
        self.assertFalse(self.wf.btn_generate.isEnabled())
        self.wf.set_controls_enabled(True)
        self.assertTrue(self.wf.btn_generate.isEnabled())


class TestDialogsAndTheme(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._orig_cwd = os.getcwd()
        os.chdir(PROJECT_ROOT)
        _ensure_qapp()

    @classmethod
    def tearDownClass(cls):
        os.chdir(cls._orig_cwd)

    def test_create_voice_dialog_vieneu_controls(self):
        dlg = CreateVoiceDialog()
        try:
            self.assertTrue(hasattr(dlg, "btn_subtab_std"))
            self.assertTrue(hasattr(dlg, "btn_subtab_cross"))
            self.assertTrue(hasattr(dlg, "btn_subtab_mix"))
            self.assertTrue(dlg.subtabs.tabBar().isHidden())
            self.assertEqual(dlg.cb_emotion_style.currentData(), "pure")
            self.assertFalse(dlg.chk_studio_mastering.isChecked())
            self.assertTrue(hasattr(dlg, "chk_clone_denoise"))
            self.assertFalse(dlg.chk_clone_denoise.isChecked())
            self.assertEqual(dlg.mix_widget.txt_calib_text.maximumHeight(), 82)
            self.assertEqual(len(dlg.mix_widget.INSTRUCT_OPTIONS), 8)
            self.assertEqual(dlg.cross_widget.cached_sr, 48000)
            self.assertGreaterEqual(dlg.btn_stop.minimumWidth(), 90)
        finally:
            dlg.close()
            dlg.deleteLater()

    def test_voice_prepare_worker_runs_without_denoise_attribute_error(self):
        mock_client = MagicMock()
        mock_client.smart_prepare_voice.return_value = {
            "ref_text": "Xin chào các bạn.",
            "clean_audio_bytes": b"RIFF",
            "original_duration": 9.1,
            "trimmed_duration": 7.5,
            "cutoff_removed_sec": 1.6,
            "cutoff_head_sec": 0.0,
            "cutoff_tail_sec": 1.6,
            "word_count": 4,
            "studio_mastering_applied": False,
        }
        worker = VoicePrepareWorker(
            ref_audio_path="dummy.mp3",
            ref_text="",
            auto_transcribe=True,
            smart_trim=True,
            smart_trim_head=True,
            smart_trim_tail=True,
            normalize_rms=True,
            studio_mastering=False,
            colab_client=mock_client,
        )
        self.assertFalse(worker.denoise)
        outcomes = []
        worker.finished.connect(lambda res, err: outcomes.append((res, err)))
        worker.run()
        self.assertEqual(len(outcomes), 1)
        res, err = outcomes[0]
        self.assertEqual(err, "")
        self.assertEqual(res["ref_text"], "Xin chào các bạn.")
        mock_client.smart_prepare_voice.assert_called_once()
        self.assertNotIn("denoise", mock_client.smart_prepare_voice.call_args.kwargs)

    def test_liquid_message_box_classification(self):
        box = LiquidMessageBox("information", "Hoàn thành", "Xuất audio 48kHz thành công!")
        try:
            self.assertEqual(box.visual_kind, "success")
            self.assertEqual(box.windowTitle(), "VieNeu Studio · Hoàn thành")
        finally:
            box.close()
            box.deleteLater()

    def test_settings_dialog_hf_token_roundtrip(self):
        dlg = SettingsDialog({"hf_token": "hf_demo_token_abc", "temperature": 0.72})
        try:
            self.assertEqual(dlg.txt_hf_token.text(), "hf_demo_token_abc")
            dlg.txt_hf_token.setText("  hf_updated_token_xyz  ")
            dlg.save_and_accept()
            saved = dlg.get_config()
            self.assertEqual(saved["hf_token"], "hf_updated_token_xyz")
        finally:
            dlg.close()
            dlg.deleteLater()

    def test_about_dialog_renders_and_theme_switching_dark_and_light(self):
        about_dlg = AboutDialog()
        about_dlg.close()
        about_dlg.deleteLater()
        light_qss = get_theme_stylesheet("light")
        self.assertEqual(styles.CURRENT_THEME, "light")
        self.assertIn("#f1f5f9", light_qss)

        combo = StudioComboBox(["A", "B"])
        combo.refresh_theme_style()

        dark_qss = get_theme_stylesheet("dark")
        self.assertEqual(styles.CURRENT_THEME, "dark")
        self.assertNotEqual(light_qss, dark_qss)
        combo.refresh_theme_style()
        combo.deleteLater()


class TestColabClientAndTextChunking(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._orig_cwd = os.getcwd()
        os.chdir(PROJECT_ROOT)

    @classmethod
    def tearDownClass(cls):
        os.chdir(cls._orig_cwd)

    def test_version_sample_rate_and_batch_size(self):
        self.assertEqual(EXPECTED_SERVER_VERSION, "2026.12.07-vieneu-v3-turbo-v4")
        self.assertEqual(DEFAULT_SAMPLE_RATE, 48000)
        self.assertEqual(get_colab_batch_size(), 64)

    def test_colab_client_adaptive_batch_propagation(self):
        client = ColabClient("https://unit-test-adaptive.trycloudflare.com")
        self.assertEqual(client.get_effective_batch_size(), 64)

        fake_health = MagicMock()
        fake_health.status_code = 200
        fake_health.json.return_value = {
            "status": "ready",
            "server_version": EXPECTED_SERVER_VERSION,
            "gpu_info": "Tesla T4 x2",
            "gpu_count": 2,
            "max_batch_size": 64,
            "recommended_batch_size": 128,
        }
        with patch("vieneu_studio.utils.colab_client.requests.get", return_value=fake_health):
            info = client.ping()

        self.assertEqual(info["recommended_batch_size"], 128)
        self.assertEqual(client.gpu_count, 2)
        self.assertEqual(client.max_batch_size, 64)
        self.assertEqual(client.get_effective_batch_size(), 128)

    def test_cloud_scripts_have_vieneu_contract(self):
        for loader in (load_colab_run_script, load_kaggle_run_script):
            src = loader()
            self.assertIn("blaze-voice-ai/vienue-v3-turbo-enhanced", src)
            self.assertIn("pnnbao-ump/VieNeu-TTS-v3-Turbo", src)
            self.assertIn("VIENEU_SAMPLE_RATE", src)
            self.assertIn("48000", src)
            self.assertIn("_detect_optimal_batch_size", src)
            self.assertIn("_QAAudioDataset", src)
            self.assertIn("_qa_transcribe_batch", src)
            self.assertIn("recommended_batch_size", src)
            self.assertIn("_find_available_port", src)
            self.assertIn("_wait_for_tunnel_ready", src)
            # Lossless FLAC fast transfer & time-domain WSOLA speed stretch & batch=64 parity
            self.assertIn('format="FLAC"', src)
            self.assertNotIn('format="MP3"', src)
            self.assertIn("signal.correlate", src)
            self.assertNotIn("librosa.effects.time_stretch", src)
            self.assertNotIn("return 128", src)
            self.assertIn("đọt mun", src)
            self.assertIn("_build_vi_collocation_phoneme_dict", src)
            self.assertIn("_VI_PHONEME_DICT", src)
            self.assertIn("speech_rms_thresh: float = 0.0006", src)
            self.assertIn("</?en>", src)

        injected = inject_hf_token_into_script(load_colab_run_script(), hf_token="hf_custom_key")
        self.assertIn('HF_TOKEN = "hf_custom_key"', injected)

    def test_format_colab_http_error_530(self):
        msg = format_colab_http_error(530, "Origin DNS error")
        self.assertIn("530", msg)
        self.assertIn("Cloudflare", msg)

    def test_doh_resolution_cache_and_invalidation(self):
        host = "unit-test-tunnel.trycloudflare.com"
        ColabClient.invalidate_doh_cache(host)

        fake_resp = MagicMock()
        fake_resp.status_code = 200
        fake_resp.json.return_value = {"Answer": [{"type": 1, "data": "104.21.10.20", "TTL": 300}]}

        with patch("vieneu_studio.utils.colab_client.requests.get", return_value=fake_resp):
            ip = ColabClient.resolve_host_via_doh(host)
        self.assertEqual(ip, "104.21.10.20")
        self.assertEqual(ColabClient.get_cached_doh_ip(host), "104.21.10.20")

        ColabClient.invalidate_doh_cache(host)
        self.assertEqual(ColabClient.get_cached_doh_ip(host), "")

    def test_chunk_text_punctuation_preserves_short_and_splits_long(self):
        short_vi = "Arsenal hòa Tottenham 1-1 đã khép lại."
        self.assertEqual(chunk_text_punctuation(short_vi), [short_vi])

        long_text = (
            "Arsenal hòa Tottenham 1-1 trong trận derby Bắc London kịch tính đến phút bù giờ cuối cùng. "
            "Toàn văn phán quyết mới nhất vừa được ban tổ chức công bố chính thức ngay sau cuộc họp khẩn. "
            "Không một cổ động viên nào nghĩ kịch bản đảo chiều khó tin như vậy lại có thể xảy ra trừ khi đối thủ chơi thiếu người. "
            "Premier League tuần này chắc chắn sẽ còn chứng kiến nhiều biến động bất ngờ ở nhóm dẫn đầu bảng xếp hạng."
        )
        chunks = chunk_text_punctuation(long_text)
        self.assertGreaterEqual(len(chunks), 2)
        joined = " ".join(chunks)
        self.assertIn("Arsenal hòa Tottenham 1-1", joined)
        self.assertIn("trừ khi", joined)


if __name__ == "__main__":
    unittest.main()
