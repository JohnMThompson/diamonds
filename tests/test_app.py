import os
import sys

import pytest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import app as app_module  # noqa: E402


VALID_FORM = {
    'center_carat': '1.2',
    'center_color': 'G',
    'center_clarity': 'VS1',
    'side_carat': '0.5',
    'side_color': 'H',
    'side_clarity': 'VS2',
    'setting': '2500',
}


@pytest.fixture
def client():
    app_module.app.config['TESTING'] = True
    return app_module.app.test_client()


def test_home_page_loads(client):
    response = client.get('/')
    assert response.status_code == 200
    assert 'Diamond Pricing App' in response.get_data(as_text=True)


def test_predict_valid_ring(client):
    response = client.post('/predict', data=VALID_FORM)
    html = response.get_data(as_text=True)

    assert response.status_code == 200
    # Center $9669 + two side stones at $1099 each + $2500 setting
    assert '<b>Total cost:</b> $14367' in html
    assert '<b>Center stone cost:</b> $9669' in html
    assert '<b>Side stone cost:</b> $1099 each ($2198 for 2)' in html
    assert '<b>Setting cost:</b> $2500' in html


def test_predict_does_not_swap_color_and_clarity(client):
    response = client.post('/predict', data=VALID_FORM)
    html = response.get_data(as_text=True)

    # Passing [carat, clarity, color] instead of the training order
    # [carat, color, clarity] produces $13345 for this ring.
    assert '$14367' in html
    assert '$13345' not in html


def test_predict_normalizes_case_and_whitespace(client):
    form = dict(VALID_FORM)
    form.update({
        'center_color': ' g ',
        'center_clarity': 'vs1',
        'side_color': 'h',
        'side_clarity': ' vs2 ',
    })
    response = client.post('/predict', data=form)
    html = response.get_data(as_text=True)

    assert response.status_code == 200
    assert '<b>Total cost:</b> $14367' in html


@pytest.mark.parametrize('field,value,message', [
    ('center_color', 'Z', 'Center stone color must be one of'),
    ('side_clarity', 'VS3', 'Side stone clarity must be one of'),
    ('center_carat', 'abc', 'Center stone carat weight must be a number'),
    ('side_carat', '0', 'Side stone carat weight must be greater than 0'),
    ('setting', 'abc', 'Setting cost must be a number'),
    ('setting', '-10', 'Setting cost cannot be negative'),
])
def test_predict_rejects_invalid_input(client, field, value, message):
    form = dict(VALID_FORM)
    form[field] = value
    response = client.post('/predict', data=form)
    html = response.get_data(as_text=True)

    assert response.status_code == 400
    assert message in html
    assert 'Total cost:' not in html
