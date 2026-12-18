
import { useState, type FormEvent } from 'react'

const API_BASE_URL =
    import.meta.env.VITE_API_BASE_URL ||
    'https://autovalue-ai-backend.vercel.app'

const brands = [
    'Audi',
    'BMW',
    'Ford',
    'Hyundai',
    'Mercedes-Benz',
    'Skoda',
    'Toyota',
    'Vauxhall',
    'Volkswagen',
]

interface Vehicle {
    brand: string
    model: string
    transmission: string
    fuel_type: string
    vehicle_age: string
    mileage: string
    engine_size: string
    tax: string
    mpg: string
}

interface PredictionResponse {
    market: string
    currency: string
    predicted_price: number
    model_name: string
}

const initialVehicle = (): Vehicle => ({
    brand: 'Audi',
    model: '',
    transmission: 'Manual',
    fuel_type: 'Petrol',
    vehicle_age: '3',
    mileage: '20000',
    engine_size: '1.4',
    tax: '150',
    mpg: '55.4',
})

function VehicleForm({
    title,
    vehicle,
    onChange,
}: {
    title: string
    vehicle: Vehicle
    onChange: (field: keyof Vehicle, value: string) => void
}) {
    return (
        <div className="compare-form-card">
            <div className="form-heading">
                <div>
                    <span className="form-overline">VEHICLE DETAILS</span>
                    <h3>{title}</h3>
                    <p>Enter the specifications of this vehicle.</p>
                </div>
            </div>

            <div className="form-grid">
                <label className="field">
                    <span>Brand *</span>
                    <select
                        value={vehicle.brand}
                        onChange={(e) => onChange('brand', e.target.value)}
                    >
                        {brands.map((brand) => (
                            <option key={brand}>{brand}</option>
                        ))}
                    </select>
                </label>

                <label className="field">
                    <span>Model *</span>
                    <input
                        required
                        value={vehicle.model}
                        onChange={(e) => onChange('model', e.target.value)}
                        placeholder="e.g. A1, Golf, Focus"
                    />
                </label>

                <label className="field">
                    <span>Transmission *</span>
                    <select
                        value={vehicle.transmission}
                        onChange={(e) => onChange('transmission', e.target.value)}
                    >
                        <option>Manual</option>
                        <option>Automatic</option>
                        <option>Semi-Auto</option>
                    </select>
                </label>

                <label className="field">
                    <span>Fuel type *</span>
                    <select
                        value={vehicle.fuel_type}
                        onChange={(e) => onChange('fuel_type', e.target.value)}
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
                        value={vehicle.vehicle_age}
                        onChange={(e) => onChange('vehicle_age', e.target.value)}
                    />
                </label>

                <label className="field">
                    <span>Mileage (miles) *</span>
                    <input
                        required
                        type="number"
                        min="0"
                        value={vehicle.mileage}
                        onChange={(e) => onChange('mileage', e.target.value)}
                    />
                </label>

                <label className="field">
                    <span>Engine size (litres) *</span>
                    <input
                        required
                        type="number"
                        min="0"
                        step="0.1"
                        value={vehicle.engine_size}
                        onChange={(e) => onChange('engine_size', e.target.value)}
                    />
                </label>

                <label className="field">
                    <span>Annual road tax (£)</span>
                    <input
                        type="number"
                        min="0"
                        step="0.01"
                        value={vehicle.tax}
                        onChange={(e) => onChange('tax', e.target.value)}
                    />
                </label>

                <label className="field field-full">
                    <span>Fuel efficiency (MPG)</span>
                    <input
                        type="number"
                        min="0.01"
                        step="0.1"
                        value={vehicle.mpg}
                        onChange={(e) => onChange('mpg', e.target.value)}
                    />
                </label>
            </div>
        </div>
    )
}

async function predictVehicle(
    vehicle: Vehicle,
): Promise<PredictionResponse> {
    const response = await fetch(`${API_BASE_URL}/api/v1/uk/predict`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
            brand: vehicle.brand,
            model: vehicle.model,
            transmission: vehicle.transmission,
            fuel_type: vehicle.fuel_type,
            vehicle_age: Number(vehicle.vehicle_age),
            mileage: Number(vehicle.mileage),
            engine_size: Number(vehicle.engine_size),
            tax: vehicle.tax === '' ? null : Number(vehicle.tax),
            mpg: vehicle.mpg === '' ? null : Number(vehicle.mpg),
        }),
    })

    const data = await response.json()

    if (!response.ok) {
        throw new Error(
            typeof data.detail === 'string'
                ? data.detail
                : 'Unable to predict this vehicle.',
        )
    }

    return data as PredictionResponse
}

function CompareCars() {
    const [vehicleA, setVehicleA] = useState<Vehicle>(initialVehicle())
    const [vehicleB, setVehicleB] = useState<Vehicle>({
        ...initialVehicle(),
        brand: 'BMW',
        model: '',
        transmission: 'Automatic',
        engine_size: '2.0',
        mileage: '25000',
        mpg: '45',
    })

    const [resultA, setResultA] = useState<PredictionResponse | null>(null)
    const [resultB, setResultB] = useState<PredictionResponse | null>(null)
    const [loading, setLoading] = useState(false)
    const [error, setError] = useState('')

    const updateVehicle = (
        setter: React.Dispatch<React.SetStateAction<Vehicle>>,
        field: keyof Vehicle,
        value: string,
    ) => {
        setter((previous) => ({ ...previous, [field]: value }))
    }

    const handleCompare = async (event: FormEvent<HTMLFormElement>) => {
        event.preventDefault()
        setLoading(true)
        setError('')
        setResultA(null)
        setResultB(null)

        try {
            const [predictionA, predictionB] = await Promise.all([
                predictVehicle(vehicleA),
                predictVehicle(vehicleB),
            ])

            setResultA(predictionA)
            setResultB(predictionB)
        } catch (err) {
            setError(
                err instanceof Error
                    ? err.message
                    : 'Unable to compare vehicles. Please try again.',
            )
        } finally {
            setLoading(false)
        }
    }

    const formatPrice = (price: number) =>
        price.toLocaleString('en-GB', {
            style: 'currency',
            currency: 'GBP',
            minimumFractionDigits: 2,
            maximumFractionDigits: 2,
        })

    const difference =
        resultA && resultB
            ? Math.abs(resultA.predicted_price - resultB.predicted_price)
            : null

    return (
        <main className="app-shell">
            <section className="workspace">
                <div className="section-heading">
                    <div>
                        <span className="section-kicker">
                            <span className="section-kicker-line" />
                            VEHICLE COMPARISON
                        </span>
                        <h2>Two cars. One clearer decision.</h2>
                        <p>
                            Enter two vehicles and compare their estimated UK market
                            valuations using the same machine-learning model.
                        </p>
                    </div>
                    <span className="currency-tag">GBP £</span>
                </div>

                <form onSubmit={handleCompare}>
                    <div className="compare-grid">
                        <VehicleForm
                            title="Vehicle A"
                            vehicle={vehicleA}
                            onChange={(field, value) =>
                                updateVehicle(setVehicleA, field, value)
                            }
                        />

                        <VehicleForm
                            title="Vehicle B"
                            vehicle={vehicleB}
                            onChange={(field, value) =>
                                updateVehicle(setVehicleB, field, value)
                            }
                        />
                    </div>

                    <button
                        className="predict-button"
                        type="submit"
                        disabled={loading}
                    >
                        {loading ? 'Comparing vehicles...' : 'Compare vehicle values'}
                        {!loading && <span aria-hidden="true">→</span>}
                    </button>
                </form>

                {error && (
                    <div className="error-message" role="alert">
                        {error}
                    </div>
                )}

                {resultA && resultB && (
                    <section className="compare-results" aria-live="polite">
                        <span className="section-kicker">COMPARISON RESULTS</span>
                        <h3>Estimated vehicle valuations</h3>

                        <div className="compare-result-grid">
                            <article className="compare-result-card">
                                <span>VEHICLE A · {vehicleA.brand}</span>
                                <h4>{vehicleA.model}</h4>
                                <strong>{formatPrice(resultA.predicted_price)}</strong>
                                <p>{resultA.model_name}</p>
                            </article>

                            <article className="compare-result-card">
                                <span>VEHICLE B · {vehicleB.brand}</span>
                                <h4>{vehicleB.model}</h4>
                                <strong>{formatPrice(resultB.predicted_price)}</strong>
                                <p>{resultB.model_name}</p>
                            </article>
                        </div>

                        <div className="comparison-difference">
                            <span>DIFFERENCE IN ESTIMATED VALUE</span>
                            <strong>
                                {difference !== null ? formatPrice(difference) : ''}
                            </strong>
                            <p>
                                {resultA.predicted_price > resultB.predicted_price
                                    ? 'Vehicle A has the higher estimated value.'
                                    : resultB.predicted_price > resultA.predicted_price
                                        ? 'Vehicle B has the higher estimated value.'
                                        : 'Both vehicles have the same estimated value.'}
                            </p>
                        </div>
                    </section>
                )}

                <p className="workspace-disclaimer">
                    Both estimates use the same prediction model and are indicative
                    only. They are not guaranteed sale prices or a substitute for
                    vehicle inspection.
                </p>
            </section>
        </main>
    )
}

export default CompareCars
