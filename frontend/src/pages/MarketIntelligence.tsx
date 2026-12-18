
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

function MarketIntelligence() {
    return (
        <main className="app-shell">
            <section className="workspace">
                <div className="section-heading">
                    <div>
                        <span className="section-kicker">
                            <span className="section-kicker-line" />
                            UK AUTOMOTIVE DATA
                        </span>
                        <h2>Market Intelligence.</h2>
                        <p>
                            Explore the data behind AutoValue AI and understand the
                            machine-learning performance powering our vehicle valuations.
                        </p>
                    </div>
                    <span className="currency-tag">UK · GBP</span>
                </div>

                <div className="market-metrics">
                    <article className="market-metric">
                        <span className="market-metric-label">PROCESSED RECORDS</span>
                        <strong>108,539</strong>
                        <span>UK used-car records</span>
                    </article>
                    <article className="market-metric">
                        <span className="market-metric-label">BRAND COVERAGE</span>
                        <strong>09</strong>
                        <span>Vehicle manufacturers</span>
                    </article>
                    <article className="market-metric">
                        <span className="market-metric-label">TEST MAE</span>
                        <strong>£1,138.86</strong>
                        <span>Mean absolute error</span>
                    </article>
                    <article className="market-metric">
                        <span className="market-metric-label">TEST R²</span>
                        <strong>0.9607</strong>
                        <span>Model test-set score</span>
                    </article>
                </div>

                <section className="market-section">
                    <div className="market-section-heading">
                        <div>
                            <span className="section-kicker">DATASET COVERAGE</span>
                            <h3>Brands represented in our dataset.</h3>
                            <p>
                                The current valuation model covers these nine UK vehicle
                                brands.
                            </p>
                        </div>
                    </div>

                    <div className="brand-grid">
                        {brands.map((brand, index) => (
                            <div className="brand-card" key={brand}>
                                <span className="brand-card-number">
                                    {String(index + 1).padStart(2, '0')}
                                </span>
                                <strong>{brand}</strong>
                                <span className="brand-card-status">MODEL COVERAGE</span>
                            </div>
                        ))}
                    </div>
                </section>

                <section className="market-section">
                    <div className="market-section-heading">
                        <div>
                            <span className="section-kicker">MODEL PERFORMANCE</span>
                            <h3>How accurately does the model predict?</h3>
                            <p>
                                Final Extra Trees model evaluation on the held-out test
                                dataset.
                            </p>
                        </div>
                    </div>

                    <div className="performance-grid">
                        <article className="performance-card">
                            <span>MEAN ABSOLUTE ERROR</span>
                            <strong>£1,138.86</strong>
                            <p>
                                Average absolute difference between predicted and actual
                                vehicle prices.
                            </p>
                        </article>
                        <article className="performance-card">
                            <span>ROOT MEAN SQUARED ERROR</span>
                            <strong>£1,924.69</strong>
                            <p>
                                Measures prediction error while giving larger errors more
                                weight.
                            </p>
                        </article>
                        <article className="performance-card">
                            <span>R² SCORE</span>
                            <strong>96.07%</strong>
                            <p>
                                Proportion of test-set price variation explained by the
                                model.
                            </p>
                        </article>
                    </div>
                </section>

                <section className="market-note">
                    <span className="section-kicker">IMPORTANT CONTEXT</span>
                    <h3>Data-driven estimates, not live market listings.</h3>
                    <p>
                        These figures describe the dataset and the model's evaluation.
                        They are not live asking prices, current average selling prices
                        or guaranteed transaction values. Actual vehicle prices can vary
                        with condition, location, specification and market conditions.
                    </p>
                </section>
            </section>
        </main>
    )
}

export default MarketIntelligence
