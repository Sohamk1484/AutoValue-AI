
import { BrowserRouter, NavLink, Route, Routes } from 'react-router-dom'
import PricePrediction from './pages/PricePrediction'
import MarketIntelligence from './pages/MarketIntelligence'
import CompareCars from './pages/CompareCars'
import About from './pages/About'
import './App.css'

function Navigation() {
  return (
    <header className="topbar">
      <a className="brand" href="/" aria-label="AutoValue AI home">
        <span className="brand-mark">AV</span>
        <span>AutoValue<span className="brand-highlight"> AI</span></span>
      </a>

      <nav className="navigation" aria-label="Main navigation">
        <NavLink to="/" end>Home</NavLink>
        <NavLink to="/predict">Price prediction</NavLink>
        <NavLink to="/market">Market intelligence</NavLink>
        <NavLink to="/compare">Compare cars</NavLink>
        <NavLink to="/about">About</NavLink>
      </nav>

      <span className="market-badge">
        <span className="market-indicator" />
        UK MARKET
      </span>
    </header>
  )
}

function Home() {
  return (
    <main className="app-shell">
      <section className="hero-section">
        <div className="hero-image" aria-hidden="true">
          <img
            src="https://images.unsplash.com/photo-1503376780353-7e6692767b70?auto=format&fit=crop&w=2000&q=85"
            alt=""
          />
        </div>
        <div className="hero-overlay" />
        <div className="hero-content">
          <div className="eyebrow">
            <span className="status-dot" />
            UK AUTOMOTIVE INTELLIGENCE
          </div>

          <h1>
            Every car has
            <br />
            a value.
            <br />
            <span>Know yours.</span>
          </h1>

          <p className="hero-description">
            Discover the estimated value of your vehicle with intelligent
            machine learning, powered by real UK used-car market data.
          </p>

          <div className="hero-actions">
            <NavLink className="hero-cta" to="/predict">
              Discover your car's value <span aria-hidden="true">→</span>
            </NavLink>
            <NavLink className="hero-secondary" to="/about">
              Explore AutoValue AI
            </NavLink>
          </div>

          <div className="hero-stats">
            <div className="hero-stat">
              <strong>108K+</strong>
              <span>Vehicle records</span>
            </div>
            <div className="hero-stat">
              <strong>9</strong>
              <span>Vehicle brands</span>
            </div>
            <div className="hero-stat">
              <strong>AI</strong>
              <span>Price intelligence</span>
            </div>
          </div>
        </div>

        <div className="hero-caption">
          <span>01</span>
          <span className="hero-caption-line" />
          UK USED-CAR MARKET
        </div>
      </section>

      <section className="about-strip">
        <div className="about-content">
          <span className="section-kicker">
            <span className="section-kicker-line" />
            BUILT ON DATA
          </span>
          <h2>Smarter decisions start with better valuations.</h2>
          <p>
            Explore vehicle valuations, UK market insights and side-by-side
            comparisons, powered by machine learning.
          </p>
        </div>

        <div className="about-side">
          <span className="about-side-number">108K+</span>
          <span className="about-side-label">UK vehicle records</span>
          <span className="about-side-divider" />
          <span className="about-side-number">09</span>
          <span className="about-side-label">Vehicle brands</span>
        </div>
      </section>
    </main>
  )
}

function PageNotFound() {
  return (
    <main className="app-shell workspace">
      <div className="section-heading">
        <div>
          <span className="section-kicker">
            <span className="section-kicker-line" />
            AUTOVALUE AI
          </span>
          <h2>Page not found</h2>
          <p>The page you're looking for doesn't exist.</p>
          <NavLink to="/" className="hero-cta">
            Return home
          </NavLink>
        </div>
      </div>
    </main>
  )
}

function App() {
  return (
    <BrowserRouter>
      <Navigation />

      <Routes>
        <Route path="/" element={<Home />} />
        <Route path="/predict" element={<PricePrediction />} />
        <Route path="/market" element={<MarketIntelligence />} />
        <Route path="/compare" element={<CompareCars />} />
        <Route path="/about" element={<About />} />
        <Route path="*" element={<PageNotFound />} />
      </Routes>

      <footer className="footer">
        <a className="brand footer-brand" href="/">
          <span className="brand-mark">AV</span>
          <span>AutoValue<span className="brand-highlight"> AI</span></span>
        </a>
        <span>© 2026 AutoValue AI. Built with machine learning.</span>
        <span className="footer-market">UK MARKET · GBP</span>
      </footer>
    </BrowserRouter>
  )
}

export default App
