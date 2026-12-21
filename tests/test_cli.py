from gpu_vram_calculator.cli import main


def test_cli_70b_bf16(capsys):
    assert main(["--preset", "70B", "--precision", "bf16"]) == 0
    out = capsys.readouterr().out
    assert "Total        157.0 GB" in out
    assert "GPUs that hold it:" in out


def test_cli_rejects_bad_overhead(capsys):
    assert main(["--overhead", "150"]) == 2
    assert "overhead" in capsys.readouterr().err
