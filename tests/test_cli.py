import json
import sys
from pathlib import Path

import pytest

from quantum.cli import build_parser, main


class TestParser:
    def test_version_flag(self, capsys):
        parser = build_parser()
        with pytest.raises(SystemExit) as exc:
            parser.parse_args(["--version"])
        assert exc.value.code == 0
        captured = capsys.readouterr()
        assert "quantum" in captured.out

    def test_no_command(self, capsys):
        parser = build_parser()
        args = parser.parse_args([])
        assert args.command is None

    def test_superposition_parsing(self):
        parser = build_parser()
        args = parser.parse_args(["superposition", "--service", "svc-1", "--format", "json"])
        assert args.command == "superposition"
        assert args.service == "svc-1"
        assert args.format == "json"

    def test_entangle_parsing(self):
        parser = build_parser()
        args = parser.parse_args(["entangle", "--triplet", "a,b,c"])
        assert args.command == "entangle"
        assert args.triplet == "a,b,c"

    def test_measure_parsing(self):
        parser = build_parser()
        args = parser.parse_args(["measure", "--service", "svc", "--probe", "metrics", "--interval", "5000"])
        assert args.command == "measure"
        assert args.service == "svc"
        assert args.probe == "metrics"
        assert args.interval == 5000

    def test_tunnel_parsing(self):
        parser = build_parser()
        args = parser.parse_args(["tunnel", "--trace-file", "/tmp/traces.json"])
        assert args.command == "tunnel"
        assert args.trace_file == "/tmp/traces.json"

    def test_decoherence_parsing(self):
        parser = build_parser()
        args = parser.parse_args(["decoherence", "--cluster", "cluster-1"])
        assert args.command == "decoherence"
        assert args.cluster == "cluster-1"

    def test_state_parsing(self):
        parser = build_parser()
        args = parser.parse_args(["state", "--mesh", "prod"])
        assert args.command == "state"
        assert args.mesh == "prod"


class TestCommandExecution:
    def test_superposition_command(self, capsys):
        code = main(["superposition", "--service", "svc-1", "--format", "json"])
        assert code == 0
        captured = capsys.readouterr()
        data = json.loads(captured.out)
        assert data["service"] == "svc-1"
        assert "purity" in data

    def test_entangle_command(self, capsys):
        code = main(["entangle", "--triplet", "a,b,c", "--format", "json"])
        assert code == 0
        captured = capsys.readouterr()
        data = json.loads(captured.out)
        assert data["triplet"] == ["a", "b", "c"]
        assert "S_value" in data

    def test_entangle_invalid_triplet(self, capsys):
        code = main(["entangle", "--triplet", "a,b", "--format", "json"])
        assert code == 1

    def test_measure_command(self, capsys):
        code = main(["measure", "--service", "svc-1", "--format", "json"])
        assert code == 0
        captured = capsys.readouterr()
        data = json.loads(captured.out)
        assert data["service"] == "svc-1"
        assert "disturbance_matrix" in data

    def test_tunnel_command_default(self, capsys):
        code = main(["tunnel", "--format", "json"])
        assert code == 0
        captured = capsys.readouterr()
        data = json.loads(captured.out)
        assert isinstance(data, list)

    def test_tunnel_command_with_file(self, capsys, tmp_path):
        trace_file = tmp_path / "traces.json"
        trace_file.write_text(json.dumps([
            {
                "id": "t1",
                "spans": [{"service": "a"}, {"service": "c"}],
                "throughput_ratio": 1.0,
                "tags": ["cache"],
            }
        ]))
        code = main(["tunnel", "--trace-file", str(trace_file), "--format", "json"])
        assert code == 0
        captured = capsys.readouterr()
        data = json.loads(captured.out)
        assert isinstance(data, list)

    def test_decoherence_command(self, capsys):
        code = main(["decoherence", "--cluster", "cluster-1", "--format", "json"])
        assert code == 0
        captured = capsys.readouterr()
        data = json.loads(captured.out)
        assert "T2_ms" in data
        assert "state" in data

    def test_state_command(self, capsys):
        code = main(["state", "--mesh", "prod", "--format", "json"])
        assert code == 0
        captured = capsys.readouterr()
        data = json.loads(captured.out)
        assert "dimension" in data
        assert "mesh_quantum_state" in data
        assert "eigenvalues" in data

    def test_human_format(self, capsys):
        code = main(["superposition", "--service", "svc-1"])
        assert code == 0
        captured = capsys.readouterr()
        assert "service:" in captured.out


class TestMainEntryPoint:
    def test_main_no_args(self, capsys):
        code = main([])
        assert code == 0
        captured = capsys.readouterr()
        assert "usage:" in captured.out or "commands" in captured.out

    def test_module_main(self):
        # Ensure __main__ exists and imports correctly
        import quantum.__main__ as mm
        assert hasattr(mm, "main")
