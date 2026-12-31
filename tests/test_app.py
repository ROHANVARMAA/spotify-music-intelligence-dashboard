from pathlib import Path
from streamlit.testing.v1 import AppTest

def test_app_pages():
    app=AppTest.from_file(str(Path(__file__).resolve().parents[1]/'app.py'),default_timeout=120).run()
    assert not app.exception
    for page in ['Explore catalog','Find similar tracks','Ask the data','Data & methodology','Model lab']:
        app.radio[0].set_value(page).run(timeout=120)
        assert not app.exception, (page,app.exception)
        if page=='Ask the data':
            app.text_input[0].set_value('top tracks').run()
            assert not app.exception and len(app.info)>0


def test_navigation_filters_and_pagination():
    app=AppTest.from_file(str(Path(__file__).resolve().parents[1]/'app.py'),default_timeout=120).run()
    assert not app.exception
    app.button[0].click().run()
    assert app.radio[0].value == 'Explore catalog'
    assert not app.exception
    app.multiselect[0].set_value(['Rock']).run()
    assert not app.exception
    assert app.multiselect[0].value == ['Rock']
    app.text_input[0].set_value('not-a-real-track-9999').run()
    assert not app.exception
    assert any('No matches' in x.value for x in app.info)
    next(b for b in app.button if b.label=='Clear filters').click().run()
    assert app.multiselect[0].value == []
    app.text_input[0].set_value('').run()
    assert not app.exception
    page=next(w for w in app.selectbox if w.label=='Page')
    page.set_value(2).run()
    assert not app.exception
    assert next(w for w in app.selectbox if w.label=='Page').value==2


def test_bundled_typeface():
    import tomllib
    root = Path(__file__).resolve().parents[1]
    config = tomllib.loads((root / ".streamlit/config.toml").read_text())
    assert config["server"]["enableStaticServing"]
    assert config["theme"]["font"].startswith("Inter")
    for face in config["theme"]["fontFaces"]:
        font = root / face["url"].removeprefix("app/")
        assert font.read_bytes()[:4] == b"wOF2"
    assert "SIL OPEN FONT LICENSE" in (root / "static/Inter-OFL.txt").read_text()
