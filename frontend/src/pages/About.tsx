function About() {
    return (
        <main className="about-page">
            <section className="page-hero">
                <p className="eyebrow">ABOUT AUTOVALUE AI</p>
                <h1>Making Used-Car Valuation Smarter.</h1>
                <p>
                    AutoValue AI is a machine-learning-powered platform designed to
                    estimate UK used-car prices using historical vehicle data.
                </p>
            </section>

            <section className="market-section">
                <h2>Our Purpose</h2>
                <p>
                    Buying or selling a used car can be challenging when its fair market
                    value is unclear. AutoValue AI uses machine learning to provide
                    data-driven price estimates and help users make more informed
                    decisions.
                </p>
            </section>

            <section className="market-section">
                <h2>Technology Stack</h2>
                <div className="brand-grid">
                    {[
                        ['Python', 'Data processing and machine learning'],
                        ['Scikit-learn', 'Extra Trees regression model'],
                        ['FastAPI', 'Backend prediction API'],
                        ['React', 'Interactive user interface'],
                        ['TypeScript', 'Frontend development'],
                        ['Vite', 'Frontend build tooling'],
                    ].map(([name, description]) => (
                        <article className="brand-card" key={name}>
                            <h3>{name}</h3>
                            <p>{description}</p>
                        </article>
                    ))}
                </div>
            </section>

            <section className="market-section">
                <h2>Dataset</h2>
                <p>
                    The project uses a processed UK used-car dataset containing
                    108,539 records across nine brands: Audi, BMW, Ford, Hyundai,
                    Mercedes-Benz, Skoda, Toyota, Vauxhall and Volkswagen.
                </p>
            </section>

            <section className="market-section">
                <h2>Machine Learning Methodology</h2>
                <p>
                    We evaluated machine-learning models using a group-aware
                    training, validation and test process. The Extra Trees Regressor
                    was selected as the final model and trained for vehicle price
                    estimation.
                </p>
            </section>

            <section className="market-section">
                <h2>Model Performance</h2>
                <div className="market-metrics">
                    <article className="market-metric">
                        <span>Test MAE</span>
                        <strong>£1,138.86</strong>
                    </article>
                    <article className="market-metric">
                        <span>Test RMSE</span>
                        <strong>£1,924.69</strong>
                    </article>
                    <article className="market-metric">
                        <span>Test R²</span>
                        <strong>0.9607</strong>
                    </article>
                </div>
            </section>

            <section className="market-section">
                <h2>Limitations and Disclaimer</h2>
                <p>
                    Predicted prices are estimates based on historical training data.
                    They are not guaranteed selling prices, professional vehicle
                    valuations or live market quotations. Actual prices can vary
                    depending on vehicle condition, service history, location,
                    demand and other factors not fully represented by the model.
                </p>
            </section>
        </main>
    )
}

export default About