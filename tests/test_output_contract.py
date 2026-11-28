from pathlib import Path

def test_pipeline_and_dashboard_entrypoints_exist():
    root=Path(__file__).resolve().parents[1]
    assert (root/"app.py").exists()
    assert (root/"src"/"pipeline.py").exists()
    assert (root/"src"/"modeling.py").exists()
