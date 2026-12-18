
import { useState, type FormEvent } from 'react'

const API_BASE_URL =
    import.meta.env.VITE_API_BASE_URL ||
    'https://autovalue-ai-backend.vercel.app'

interface PredictionResponse {
    market: string
    currency: string
    predicted_price: number
    model_name: string
}

function PricePrediction() {
    const [form, setForm] = useState({
        brand: 'Audi',
        model: 'A1',
        transmission: 'Manual',
        fuel_type: 'Petrol',
        vehicle_age: '3',
        mileage: '15735',
        engine_size: '1.4',
        tax: '150',
        mpg: '55.4',
    })

    const [prediction, setPrediction] =
        useState<PredictionResponse | null>(null)
    const [loading, setLoading] = useState(false)
    const [error, setError] = useState('')

    const updateField = (field: string, value: string) => {
        setForm((previous) => ({ ...previous, [field]: value }))
    }

    const handleSubmit = async (event: FormEvent<HTMLFormElement>) => {
        event.preventDefault()
        setLoading(true)
        setError('')
        setPrediction(null)

        try {
            const response = await fetch(
                `${API_BASE_URL}/api/v1/uk/predict`,
                {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify({
                        brand: form.brand,
                        model: form.model,
                        transmission: form.transmission,
                        fuel_type: form.fuel_type,
                        vehicle_age: Number(form.vehicle_age),
                        mileage: Number(form.mileage),
                        engine_size: Number(form.engine_size),
                        tax: form.tax === '' ? null : Number(form.tax),
                        mpg: form.mpg === '' ? null : Number(form.mpg),
                    }),
                },
            )

            const data = await response.json()

            if (!response.ok) {
                throw new Error(
                    data.detail || 'Unable to generate prediction.',
                )
            }

            setPrediction(data)
        } catch (err) {
            setError(
                err instanceof Error
                    ? err.message
                    : 'Something went wrong. Please try again.',
            )
        } finally {
            setLoading(false)
        }
    }

    return (
        <main className="app-shell">
            <section className="workspace" id="predict">
                <div className="section-heading">
                    <div>
                        <span className="section-kicker">
                            <span className="section-kicker-line" />
                            VEHICLE VALUATION
                        </span>
                        <h2>Know what your car is worth.</h2>
                        <p>
                            Enter your vehicle details to receive an AI-powered market
                            estimate.
                        </p>
                    </div>
                    <span className="currency-tag">GBP £</span>
                </div>

                <div className="prediction-layout">
                    <form className="prediction-form" onSubmit={handleSubmit}>
                        <div className="form-heading">
                            <div>
                                <span className="form-overline">YOUR VEHICLE</span>
                                <h3>Vehicle information</h3>
                                <p>Complete the details below to calculate your estimate.</p>
                            </div>
                            <span className="step-indicator">01 / 01</span>
                        </div>

                        <div className="form-grid">
                            <label className="field">
                                <span>Brand *</span>
                                <select
                                    value={form.brand}
                                    onChange={(e) => updateField('brand', e.target.value)}
                                >
                                    {[
                                        'Audi',
                                        'BMW',
                                        'Mercedes-Benz',
                                        'Ford',
                                        'Hyundai',
                                        'Skoda',
                                        'Toyota',
                                        'Vauxhall',
                                        'Volkswagen',
                                    ].map((brand) => (
                                        <option key={brand}>{brand}</option>
                                    ))}
                                </select>
                            </label>

                            <label className="field">
                                <span>Model *</span>
                                <input
                                    required
                                    value={form.model}
                                    onChange={(e) => updateField('model', e.target.value)}
                                    placeholder="e.g. A1, Golf, Focus"
                                />
                            </label>

                            <label className="field">
                                <span>Transmission *</span>
                                <select
                                    value={form.transmission}
                                    onChange={(e) => updateField('transmission', e.target.value)}
                                >
                                    <option>Manual</option>
                                    <option>Automatic</option>
                                    <option>Semi-Auto</option>
                                </select>
                            </label>

                            <label className="field">
                                <span>Fuel type *</span>
                                <select
                                    value={form.fuel_type}
                                    onChange={(e) => updateField('fuel_type', e.target.value)}
                                >
                                    <option>Petrol</option>
                                    <option>Diesel</option>
                                    <option>Hybrid</option>
                                    <option>Electric</option>
                                    <option>Other</option>
                                </select>
                            </label>

                            <label className="field">
                                <span>Vehicle age (years) *</span>
                                <input
                                    required
                                    type="number"
                                    min="0"
                                    max="100"
                                    value={form.vehicle_age}
                                    onChange={(e) =>
                                        updateField('vehicle_age', e.target.value)
                                    }
                                />
                            </label>

                            <label className="field">
                                <span>Mileage (miles) *</span>
                                <input
                                    required
                                    type="number"
                                    min="0"
                                    step="1"
                                    value={form.mileage}
                                    onChange={(e) => updateField('mileage', e.target.value)}
                                />
                            </label>

                            <label className="field">
                                <span>Engine size (litres) *</span>
                                <input
                                    required
                                    type="number"
                                    min="0"
                                    step="0.1"
                                    value={form.engine_size}
                                    onChange={(e) =>
                                        updateField('engine_size', e.target.value)
                                    }
                                />
                            </label>

                            <label className="field">
                                <span>Annual road tax (£)</span>
                                <input
                                    type="number"
                                    min="0"
                                    step="0.01"
                                    value={form.tax}
                                    onChange={(e) => updateField('tax', e.target.value)}
                                />
                            </label>

                            <label className="field field-full">
                                <span>Fuel efficiency (MPG)</span>
                                <input
                                    type="number"
                                    min="0.01"
                                    step="0.1"
                                    value={form.mpg}
                                    onChange={(e) => updateField('mpg', e.target.value)}
                                />
                            </label>
                        </div>

                        <button
                            className="predict-button"
                            type="submit"
                            disabled={loading}
                        >
                            {loading ? 'Calculating valuation...' : 'Calculate car value'}
                            {!loading && <span aria-hidden="true">→</span>}
                        </button>

                        <p className="form-note">
                            <span aria-hidden="true">🔒</span>
                            Your vehicle information is used only to generate this prediction.
                        </p>
                    </form>

                    <aside className="result-panel">
                        <div className="result-top">
                            <span className="result-icon">£</span>
                            <div>
                                <span className="result-label">YOUR ESTIMATED VALUE</span>
                                <span className="result-subtitle">UK market valuation</span>
                            </div>
                        </div>

                        {prediction ? (
                            <div className="result-success" aria-live="polite">
                                <span className="result-currency">£</span>
                                <strong>
                                    {prediction.predicted_price.toLocaleString('en-GB', {
                                        minimumFractionDigits: 2,
                                        maximumFractionDigits: 2,
                                    })}
                                </strong>
                                <span className="result-market">UK MARKET · GBP</span>
                                <div className="result-divider" />
                                <p className="result-model">
                                    Model: {prediction.model_name}
                                </p>
                            </div>
                        ) : (
                            <div className="result-empty">
                                <div className="result-placeholder">£ — — —</div>
                                <h3>Your valuation starts here.</h3>
                                <p>
                                    Submit your vehicle details to see its estimated UK market
                                    value.
                                </p>
                            </div>
                        )}

                        {error && (
                            <div className="error-message" role="alert">
                                {error}
                            </div>
                        )}

                        <div className="result-footer">
                            <span className="result-footer-dot" />
                            {loading
                                ? 'Analysing vehicle details...'
                                : 'Powered by the AutoValue AI prediction engine'}
                        </div>
                    </aside>
                </div>

                <p className="workspace-disclaimer">
                    All valuations are estimates based on available vehicle market data
                    and are not guaranteed sale prices.
                </p>
            </section>
        </main>
    )
}

export default PricePrediction
