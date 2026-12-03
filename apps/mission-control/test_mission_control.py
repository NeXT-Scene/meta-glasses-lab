"""Tests for Mission Control FastAPI server."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

SERVER_PATH = Path(__file__).resolve().parent / "server.py"
SPEC = importlib.util.spec_from_file_location("mission_control_server", SERVER_PATH)
assert SPEC and SPEC.loader
mc = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = mc
SPEC.loader.exec_module(mc)


class _DummyVisor:
    """In-memory mock Visor RPC endpoint for isolated TestClient tests."""

    def __init__(self) -> None:
        self.calls: list[tuple[str, dict[str, Any]]] = []
        self.closed = False

    async def call(self, method: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
        payload = params or {}
        self.calls.append((method, payload))
        if method == "glasses.status":
            return {
                "paired": True,
                "link": "connected",
                "model": "Fake glasses",
                "display": True,
                "battery": 85,
                "worn": True,
            }
        return {"ok": True, "method": method}

    async def close(self) -> None:
        self.closed = True


@pytest.fixture
def client(monkeypatch: pytest.MonkeyPatch) -> TestClient:
    dummy = _DummyVisor()

    async def fake_connect_visor(_req: Any) -> _DummyVisor:
        return dummy

    monkeypatch.setattr(mc, "connect_visor", fake_connect_visor)
    monkeypatch.setattr(mc, "_probe_http", lambda url, timeout=1.2: {"online": True, "status_code": 200, "url": url})
    monkeypatch.setattr(
        mc,
        "_probe_adb",
        lambda: {"available": True, "adb_bin": "/usr/bin/adb", "devices": [{"serial": "3A231FDJG0008A", "state": "device"}]},
    )
    monkeypatch.setattr(
        mc,
        "_probe_visor_adb_ready",
        lambda _adb: {
            "ready": False,
            "device_connected": True,
            "serial": "3A231FDJG0008A",
            "visor_installed": True,
            "developer_mode_listening": False,
            "status_label": "Visor 未开启 Developer mode",
            "guidance": "请在 Pixel 8 Pro 打开 Visor → 登录配对 → 设置 → 高级 → 开启 Developer mode",
        },
    )
    monkeypatch.setattr(mc, "_probe_ollama", lambda: {"online": False, "models": []})
    monkeypatch.setattr(mc, "_probe_midi", lambda: {"available": True, "audio_devices": [], "relevant_usb": []})
    # Force fallback adapter in isolated tests so subprocess CLI calls aren't required
    monkeypatch.setattr(mc, "_load_app_module", lambda *_args, **_kwargs: None)
    mc.STATE.gsplat_visited.clear()
    mc.STATE.gsplat_sector_idx = 0
    mc.STATE.robotics_overload_count = 0
    mc.STATE.local_mps_jobs.clear()
    return TestClient(mc.app)


def test_root_serves_phidias_html(client: TestClient) -> None:
    resp = client.get("/")
    assert resp.status_code == 200
    assert "Mnesis Labs" in resp.text
    assert "演武场中控台" in resp.text


def test_api_status_aggregates_diagnostics(client: TestClient) -> None:
    resp = client.get("/api/status")
    assert resp.status_code == 200
    data = resp.json()
    assert data["ok"] is True
    assert data["fake_visor"]["http_online"] is True
    assert data["fake_visor"]["rpc_online"] is True
    assert data["glasses_status"]["model"] == "Fake glasses"
    assert data["adb"]["devices"][0]["serial"] == "3A231FDJG0008A"
    assert data["visor_adb_ready"]["serial"] == "3A231FDJG0008A"
    assert data["visor_adb_ready"]["visor_installed"] is True
    assert data["visor_adb_ready"]["ready"] is False


@pytest.mark.parametrize("app_name", ["robotics-cockpit", "gsplat-scanner", "vision-copilot", "mnesis-bee", "fun-lab"])
def test_run_app_demo_all_five_apps(client: TestClient, app_name: str) -> None:
    resp = client.post(f"/api/apps/{app_name}/demo", json={"target": "fake", "port": 8099, "mode": "stage"})
    assert resp.status_code == 200
    data = resp.json()
    assert data["ok"] is True
    assert data["app"] == app_name
    assert len(data["rpc_calls"]) >= 2


def test_run_app_demo_unknown_app_returns_404(client: TestClient) -> None:
    resp = client.post("/api/apps/nonexistent-app/demo", json={"target": "fake"})
    assert resp.status_code == 404


def test_bee_ingest_bilingual_and_ics(client: TestClient) -> None:
    resp = client.post(
        "/api/bee/ingest",
        json={
            "text": "明天下午3点记得开AIRBOT评审会，林工不喝美式只喝乌龙茶，推荐看《Spatial Memory》论文。",
            "target": "fake",
            "port": 8099,
        },
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data["ok"] is True
    assert data["ephemeral_audio_bytes"] == 0
    ex = data["extracted"]
    assert len(ex["todos"]) >= 1
    assert len(ex["events"]) >= 1
    assert "BEGIN:VCALENDAR" in ex["ics"]
    assert len(ex["recommendations"]) >= 1
    assert len(ex["people"]) >= 1
    assert data["glasses_push"]["pushed"] is True


def test_bee_ingest_mute_zone(client: TestClient) -> None:
    resp = client.post("/api/bee/ingest", json={"text": "秘密对话不要记录", "mute": True})
    assert resp.status_code == 200
    data = resp.json()
    assert data["muted"] is True
    assert data["extracted"]["todos"] == []


def test_robotics_overload_endpoint(client: TestClient) -> None:
    resp = client.post(
        "/api/robotics/overload",
        json={"target": "fake", "port": 8099, "arm": "right", "joint": "J3", "torque_nm": 19.2, "temp_c": 75.0},
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data["ok"] is True
    assert data["overload_count"] == 1
    methods = [c["method"] for c in data["rpc_calls"]]
    assert "display.layout.show" in methods
    assert "notify.post" in methods
    assert "voice.speak" in methods
    assert "band.buzz" in methods


def test_gsplat_step_advances_sectors_and_warns_overspeed(client: TestClient) -> None:
    r1 = client.post("/api/gsplat/step", json={"target": "fake", "sharpness": 150.0, "angular_velocity_dps": 20.0})
    assert r1.status_code == 200
    d1 = r1.json()
    assert d1["visited_count"] == 1
    assert d1["overspeed_warning"] is False

    r2 = client.post("/api/gsplat/step", json={"target": "fake", "sharpness": 130.0, "angular_velocity_dps": 60.0})
    assert r2.status_code == 200
    d2 = r2.json()
    assert d2["visited_count"] == 2
    assert d2["overspeed_warning"] is True


def test_design_showcase_mount(client: TestClient) -> None:
    if not (mc.DESIGN_SHOWCASE_DIR / "index.html").is_file():
        pytest.skip("design-showcase not yet present")
    resp = client.get("/design-showcase/")
    assert resp.status_code == 200
    assert "Phidias" in resp.text or "Mnesis" in resp.text


def test_probe_midi_merges_audio_and_ioreg(monkeypatch: pytest.MonkeyPatch) -> None:
    class _FakeProc:
        def __init__(self, returncode: int, stdout: str) -> None:
            self.returncode = returncode
            self.stdout = stdout

    def fake_run(cmd: list[str], **_kwargs: Any) -> _FakeProc:
        if cmd[0] == "system_profiler":
            return _FakeProc(0, '{"SPAudioDataType":[{"_items":[{"_name":"FLOW 8 (Recording)"},{"_name":"Logitech BRIO"}]}]}')
        if cmd[0] == "ioreg":
            return _FakeProc(
                0,
                '+-o Keystation@1\n  "USB Vendor Name" = "M-Audio"\n  "USB Product Name" = "Keystation 61 MK3"\n'
                '+-o MPK@2\n  "USB Vendor Name" = "AKAI"\n  "USB Product Name" = "MPK Mini Mk II"\n',
            )
        return _FakeProc(1, "")

    monkeypatch.setattr(mc.sys, "platform", "darwin")
    monkeypatch.setattr(mc.subprocess, "run", fake_run)
    res = mc._probe_midi()
    assert res["available"] is True
    assert "FLOW 8 (Recording)" in res["relevant_usb"]
    assert "Logitech BRIO" in res["relevant_usb"]
    assert "M-Audio Keystation 61 MK3" in res["relevant_usb"]
    assert "AKAI MPK Mini Mk II" in res["relevant_usb"]


@pytest.mark.parametrize("channel", ["hud", "prompter", "card", "notify"])
def test_display_push_all_channels(client: TestClient, channel: str) -> None:
    resp = client.post(
        "/api/display/push",
        json={
            "target": "fake",
            "port": 8099,
            "title": "测试标题",
            "text": "你好 Meta Display",
            "channel": channel,
            "speak": True,
            "buzz": True,
        },
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data["ok"] is True
    assert data["channel"] == channel
    methods = [c["method"] for c in data["rpc_calls"]]
    assert "voice.speak" in methods
    assert "band.buzz" in methods
    expected_primary = {
        "hud": "display.layout.show",
        "prompter": "display.prompter.show",
        "card": "display.cards.set",
        "notify": "notify.post",
    }[channel]
    assert expected_primary in methods


def test_display_push_hud_over_40_chars_clips_and_warns(client: TestClient) -> None:
    long_text = "这是一段超过四十个字的长文本输入用于验证即时直投通道的光学字数红线裁剪与提词器建议提示"
    resp = client.post(
        "/api/display/push",
        json={"target": "fake", "channel": "hud", "text": long_text, "buzz": False},
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data["over_40_chars"] is True
    assert data["clipped"] is True
    assert data["hud_chars"] <= 40
    assert data["warning"] is not None


def test_probe_visor_adb_ready_detects_listening_socket(monkeypatch: pytest.MonkeyPatch) -> None:
    class _FakeProc:
        def __init__(self, returncode: int, stdout: str) -> None:
            self.returncode = returncode
            self.stdout = stdout

    def fake_run(cmd: list[str], **_kwargs: Any) -> _FakeProc:
        if "pm" in cmd:
            return _FakeProc(0, "package:com.macedonga.visor\n")
        if "grep" in cmd:
            return _FakeProc(0, "00000000: 00000002 00000000 00010000 0001 01 12345 @visor-kit\n")
        return _FakeProc(1, "")

    monkeypatch.setattr(mc.subprocess, "run", fake_run)
    res = mc._probe_visor_adb_ready(
        {"available": True, "adb_bin": "/usr/bin/adb", "devices": [{"serial": "3A231FDJG0008A", "state": "device"}]}
    )
    assert res["ready"] is True
    assert res["visor_installed"] is True
    assert res["developer_mode_listening"] is True
    assert "真机就绪" in res["status_label"]


def test_local_mps_run_and_status_lifecycle(
    client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    captured: dict[str, Any] = {}
    out_dir = tmp_path / "mps_out"

    class _FakeSubprocess:
        def __init__(self, returncode: int, stdout_bytes: bytes, stderr_bytes: bytes = b"") -> None:
            self.returncode = returncode
            self._stdout = stdout_bytes
            self._stderr = stderr_bytes

        async def communicate(self) -> tuple[bytes, bytes]:
            (out_dir / "cache").mkdir(parents=True, exist_ok=True)
            (out_dir / "cache" / "ingest.json").write_text("{}", encoding="utf-8")
            (out_dir / "cache" / "pat_verify.json").write_text("{}", encoding="utf-8")
            (out_dir / "local_mps.rrd").write_bytes(b"RRD")
            return self._stdout, self._stderr

    summary_payload = {
        "summary": {
            "session_id": "tum-desk",
            "output_dir": str(out_dir),
            "backend_used": "da3+pycolmap_ba",
            "quality_tier": "tier2_display_local_mps",
            "frame_count": 110,
            "point_count": 25000,
            "hand_frame_count": 0,
            "privacy_stats": {"frames_processed": 110},
            "sync_offset_s": 0.0,
            "validation_ok": True,
            "pat_reader_check": {"closed_loop_trajectory": 110},
            "rrd_path": str(out_dir / "local_mps.rrd"),
            "tum_ate_rmse_m": 0.02935,
        }
    }

    async def fake_create_subprocess_exec(*cmd: str, **kwargs: Any) -> _FakeSubprocess:
        captured["cmd"] = list(cmd)
        captured["env"] = kwargs.get("env", {})
        return _FakeSubprocess(0, json.dumps(summary_payload).encode("utf-8"))

    monkeypatch.setattr(mc.asyncio, "create_subprocess_exec", fake_create_subprocess_exec)

    r_run = client.post(
        "/api/local-mps/run",
        json={
            "target": "fake",
            "port": 8099,
            "source_type": "tum",
            "tum_sequence": "freiburg1_desk",
            "backend": "auto",
            "no_hands": True,
            "no_blur": True,
            "output_dir": str(out_dir),
        },
    )
    assert r_run.status_code == 200
    d_run = r_run.json()
    job_id = d_run["job_id"]
    assert d_run["output_dir"] == str(out_dir)

    r_status = client.get(f"/api/local-mps/status/{job_id}")
    assert r_status.status_code == 200
    d_status = r_status.json()
    assert d_status["status"] == "succeeded"
    assert d_status["ate_rmse_m"] == pytest.approx(0.02935)
    assert d_status["point_count"] == 25000
    assert d_status["rrd_path"] == str(out_dir / "local_mps.rrd")
    assert d_status["glasses_push"]["pushed"] is True
    assert captured["env"]["KMP_DUPLICATE_LIB_OK"] == "TRUE"
    assert "mnesis-models" in captured["env"]["HF_HOME"]
    assert "mnesis-models" in captured["env"]["TORCH_HOME"]
    assert "--no-hands" in captured["cmd"]
    assert "--no-blur" in captured["cmd"]


def test_local_mps_status_unknown_job_and_missing_path(client: TestClient) -> None:
    assert client.get("/api/local-mps/status/doesnotexist").status_code == 404
    assert client.post("/api/local-mps/run", json={"source_type": "session"}).status_code == 422
    assert client.post("/api/local-mps/run", json={"source_type": "video"}).status_code == 422


def test_local_mps_failed_job_reports_error(
    client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    class _FailProc:
        returncode = 1

        async def communicate(self) -> tuple[bytes, bytes]:
            return b"", b"RuntimeError: synthetic backend failure"

    async def fake_fail(*_cmd: str, **_kwargs: Any) -> _FailProc:
        return _FailProc()

    monkeypatch.setattr(mc.asyncio, "create_subprocess_exec", fake_fail)
    r_run = client.post(
        "/api/local-mps/run",
        json={"source_type": "tum", "tum_sequence": "freiburg1_desk", "output_dir": str(tmp_path / "fail_out")},
    )
    assert r_run.status_code == 200
    job_id = r_run.json()["job_id"]

    r_status = client.get(f"/api/local-mps/status/{job_id}")
    assert r_status.status_code == 200
    d = r_status.json()
    assert d["status"] == "failed"
    assert "synthetic backend failure" in (d["error"] or "")
    assert d["glasses_push"]["pushed"] is True
