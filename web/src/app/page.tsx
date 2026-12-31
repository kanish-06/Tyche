/* Minimal landing shell — verifies Tyche tokens, fonts, and dark/light rendering */
export default function HomePage() {
  return (
    <main className="min-h-screen p-8 md:p-16 flex flex-col items-center justify-center gap-12">
      {/* Wordmark — GFS Didot (font-display) */}
      <header className="text-center">
        <h1 className="font-display text-5xl md:text-7xl font-normal tracking-tight text-ink">
          Tyche
        </h1>
        <p className="mt-2 text-muted text-lg font-body">
          Steer through uncertainty
        </p>
      </header>

      {/* Token verification grid */}
      <section className="w-full max-w-4xl grid grid-cols-2 md:grid-cols-4 gap-4 font-body">
        {[
          { name: 'Background', token: 'bg-bg', class: 'bg-bg border border-line', text: 'bg-bg' },
          { name: 'Surface', token: 'bg-surface', class: 'bg-surface border border-line', text: 'bg-surface' },
          { name: 'Ink', token: 'text-ink', class: 'bg-surface border border-line text-ink', text: 'text-ink' },
          { name: 'Muted', token: 'text-muted', class: 'bg-surface border border-line text-muted', text: 'text-muted' },
          { name: 'Line', token: 'border-line', class: 'bg-surface border-2 border-line', text: 'border-line' },
          { name: 'Verdigris', token: 'bg-verdigris', class: 'bg-verdigris text-white', text: 'bg-verdigris' },
          { name: 'Gilt', token: 'bg-gilt', class: 'bg-gilt text-white', text: 'bg-gilt' },
          { name: 'Tyrian', token: 'bg-tyrian', class: 'bg-tyrian text-white', text: 'bg-tyrian' },
          { name: 'Bronze', token: 'bg-bronze', class: 'bg-bronze text-white', text: 'bg-bronze' },
        ].map(({ name, token, class: cls, text }) => (
          <div key={token} className={`${cls} rounded-lg p-6 text-center min-h-[100px] flex flex-col items-center justify-center gap-2`}>
            <span className="font-display text-xl">{name}</span>
            <code className="text-sm tabular-nums font-body bg-bg/50 px-2 py-1 rounded">{text}</code>
            <code className="text-xs text-muted font-body">{token}</code>
          </div>
        ))}
      </section>

      {/* Typography scale verification */}
      <section className="w-full max-w-4xl grid gap-8 font-body">
        <h2 className="font-display text-2xl font-normal text-ink">Typography scale</h2>
        <div className="grid gap-4 md:grid-cols-3">
          <div className="bg-surface border border-line rounded-lg p-6">
            <h3 className="font-display text-3xl font-normal mb-2">Display XL</h3>
            <p className="text-muted">Section titles, wordmark</p>
          </div>
          <div className="bg-surface border border-line rounded-lg p-6">
            <h3 className="font-body text-xl font-semibold mb-2">Body Large</h3>
            <p className="text-muted">Primary content, metrics</p>
          </div>
          <div className="bg-surface border border-line rounded-lg p-6">
            <h3 className="font-body text-sm mb-2">Caption / Data</h3>
            <p className="text-muted tabular-nums">VaR 95%: $16,151.65</p>
          </div>
        </div>
      </section>

      {/* Interactive element verification */}
      <section className="w-full max-w-4xl grid gap-4 font-body">
        <h2 className="font-display text-2xl font-normal text-ink">Interactive states</h2>
        <div className="flex flex-wrap gap-4">
          <button className="bg-verdigris text-white px-6 py-3 rounded-lg font-medium hover:opacity-90 focus-visible:outline-verdigris transition-opacity">
            Primary (Verdigris)
          </button>
          <button className="bg-gilt text-white px-6 py-3 rounded-lg font-medium hover:opacity-90 focus-visible:outline-gilt transition-opacity">
            Primary Alt (Gilt)
          </button>
          <button className="bg-surface border border-line text-ink px-6 py-3 rounded-lg font-medium hover:bg-bg focus-visible:outline-verdigris transition-colors">
            Secondary
          </button>
        </div>
      </section>

      {/* Data table verification */}
      <section className="w-full max-w-4xl font-body">
        <h2 className="font-display text-2xl font-normal text-ink mb-4">Data table (tabular nums)</h2>
        <div className="overflow-x-auto bg-surface border border-line rounded-lg">
          <table className="w-full text-left">
            <thead>
              <tr className="border-b border-line">
                <th className="p-4 font-semibold text-muted">Metric</th>
                <th className="p-4 font-semibold text-muted tabular-nums">Baseline</th>
                <th className="p-4 font-semibold text-muted tabular-nums">Stressed</th>
                <th className="p-4 font-semibold text-muted tabular-nums">Δ</th>
              </tr>
            </thead>
            <tbody>
              <tr className="border-b border-line">
                <td className="p-4">VaR 95%</td>
                <td className="p-4 tabular-nums text-verdigris">$16,151.65</td>
                <td className="p-4 tabular-nums text-tyrian">$28,432.10</td>
                <td className="p-4 tabular-nums text-tyrian">+76.0%</td>
              </tr>
              <tr className="border-b border-line">
                <td className="p-4">CVaR 95%</td>
                <td className="p-4 tabular-nums text-verdigris">$20,487.75</td>
                <td className="p-4 tabular-nums text-tyrian">$35,912.40</td>
                <td className="p-4 tabular-nums text-tyrian">+75.3%</td>
              </tr>
              <tr>
                <td className="p-4">P(Loss)</td>
                <td className="p-4 tabular-nums">35.26%</td>
                <td className="p-4 tabular-nums text-tyrian">58.41%</td>
                <td className="p-4 tabular-nums text-tyrian">+23.15pp</td>
              </tr>
            </tbody>
          </table>
        </div>
      </section>

      {/* Footer */}
      <footer className="w-full max-w-4xl text-center text-muted text-sm font-body py-8 border-t border-line">
        <p>Educational project. Not investment advice.</p>
        <p className="mt-1">Tyche Risk Engine — GPU-accelerated Monte Carlo simulation</p>
      </footer>
    </main>
  );
}