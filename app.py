from flask import Flask, render_template, request
import pandas as pd
import pickle

app = Flask(__name__)

# Load pkl model
model = pickle.load(open('random_forest.pkl', 'rb'))


# Mappings must match diamonds-model-creation.py
COLOR_MAP = {'D': 1, 'E': 2, 'F': 3, 'G': 4, 'H': 5, 'I': 6, 'J': 7}
CLARITY_MAP = {'IF': 0, 'VVS1': 1, 'VVS2': 2, 'VS1': 3, 'VS2': 4,
               'SI1': 5, 'SI2': 6, 'I1': 7, 'I2': 8}

# The model was trained on numpy arrays in the CSV column order
# (Carat, Color, Clarity). Always pass features in this exact order.
FEATURE_COLUMNS = ['carat', 'color', 'clarity']


class InputError(ValueError):
    pass


def parse_stone(form, prefix, label):
    raw_carat = (form.get(prefix + '_carat') or '').strip()
    try:
        carat = float(raw_carat)
    except ValueError:
        raise InputError('{} carat weight must be a number.'.format(label))
    if carat <= 0:
        raise InputError('{} carat weight must be greater than 0.'.format(label))

    color = (form.get(prefix + '_color') or '').strip().upper()
    if color not in COLOR_MAP:
        raise InputError(
            '{} color must be one of: {}.'.format(label, ', '.join(COLOR_MAP))
        )

    clarity = (form.get(prefix + '_clarity') or '').strip().upper()
    if clarity not in CLARITY_MAP:
        raise InputError(
            '{} clarity must be one of: {}.'.format(label, ', '.join(CLARITY_MAP))
        )

    return {
        'carat': carat,
        'color': COLOR_MAP[color],
        'clarity': CLARITY_MAP[clarity],
    }


def parse_setting(form):
    raw_setting = (form.get('setting') or '').replace(',', '').replace('$', '').strip()
    try:
        setting = float(raw_setting)
    except ValueError:
        raise InputError('Setting cost must be a number.')
    if setting < 0:
        raise InputError('Setting cost cannot be negative.')
    return setting


@app.route('/')
def Home():
    return render_template('index.html')


@app.route('/predict', methods=['POST'])
def predict():
    try:
        center = parse_stone(request.form, 'center', 'Center stone')
        side = parse_stone(request.form, 'side', 'Side stone')
        setting = parse_setting(request.form)
    except InputError as error:
        return render_template('index.html', error=str(error)), 400

    test_data = pd.DataFrame([center, side], columns=FEATURE_COLUMNS)

    prediction = model.predict(test_data)

    center_prediction = int(prediction[0])
    side_stone_each = int(prediction[1])
    side_prediction = side_stone_each * 2
    total_cost = center_prediction + side_prediction + setting

    setting_display = int(setting) if setting.is_integer() else round(setting, 2)
    if isinstance(total_cost, float) and total_cost.is_integer():
        total_cost = int(total_cost)

    return render_template(
        'index.html',
        prediction_text=total_cost,
        center_stone=center_prediction,
        side_stone=side_stone_each,
        side_stones=side_prediction,
        setting_cost=setting_display
    )


if __name__ == '__main__':
    app.run(debug=True)
