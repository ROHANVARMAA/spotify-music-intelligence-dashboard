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
