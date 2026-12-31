import {
  balanceWeights,
  calculateTotalWeight,
  validateForm,
  normalizeTicker,
  hasDuplicateTickers,
  hasEmptyTicker,
  DEFAULT_SIMULATION_PARAMS,
} from '@/lib/simulation';

describe('PortfolioBuilder Utilities (from simulation.ts)', () => {
  describe('normalizeTicker', () => {
    it('normalizes ticker to uppercase and trims', () => {
      expect(normalizeTicker(' aapl ')).toBe('AAPL');
      expect(normalizeTicker('MsFt')).toBe('MSFT');
    });
  });

  describe('hasDuplicateTickers', () => {
    it('detects duplicate tickers case-insensitively', () => {
      expect(hasDuplicateTickers(['AAPL', 'MSFT', 'aapl'])).toBe(true);
      expect(hasDuplicateTickers(['AAPL', 'MSFT', 'GOOGL'])).toBe(false);
    });

    it('ignores empty strings', () => {
      expect(hasDuplicateTickers(['AAPL', '', 'MSFT'])).toBe(false);
    });
  });

  describe('hasEmptyTicker', () => {
    it('detects empty tickers', () => {
      expect(hasEmptyTicker(['AAPL', ''])).toBe(true);
      expect(hasEmptyTicker(['AAPL', 'MSFT'])).toBe(false);
    });
  });

  describe('calculateTotalWeight', () => {
    it('sums weights correctly', () => {
      const rows = [
        { id: '1', ticker: 'AAPL', weight: 0.35 },
        { id: '2', ticker: 'MSFT', weight: 0.30 },
        { id: '3', ticker: 'TLT', weight: 0.20 },
        { id: '4', ticker: 'GLD', weight: 0.15 },
      ];
      expect(calculateTotalWeight(rows)).toBeCloseTo(1.0, 10);
    });

    it('handles zero weights', () => {
      const rows = [
        { id: '1', ticker: 'AAPL', weight: 0 },
        { id: '2', ticker: 'MSFT', weight: 0.5 },
      ];
      expect(calculateTotalWeight(rows)).toBeCloseTo(0.5, 10);
    });
  });

  describe('balanceWeights', () => {
    it('proportionally rescales weights to 100%', () => {
      const rows = [
        { id: '1', ticker: 'AAPL', weight: 0.5 },
        { id: '2', ticker: 'MSFT', weight: 0.3 },
        { id: '3', ticker: 'TLT', weight: 0.1 },
      ];
      const balanced = balanceWeights(rows);
      const total = calculateTotalWeight(balanced);
      expect(Math.abs(total - 1)).toBeLessThan(1e-9);
      // Proportions preserved
      expect(balanced[0].weight / balanced[1].weight).toBeCloseTo(0.5 / 0.3, 5);
    });

    it('splits evenly when all weights are zero but tickers exist', () => {
      const rows = [
        { id: '1', ticker: 'AAPL', weight: 0 },
        { id: '2', ticker: 'MSFT', weight: 0 },
        { id: '3', ticker: 'TLT', weight: 0 },
      ];
      const balanced = balanceWeights(rows);
      const total = calculateTotalWeight(balanced);
      expect(Math.abs(total - 1)).toBeLessThan(1e-9);
      // Each should be ~0.333...
      balanced.forEach(row => {
        expect(row.weight).toBeCloseTo(1 / 3, 4);
      });
    });

    it('keeps empty ticker rows at zero weight', () => {
      const rows = [
        { id: '1', ticker: 'AAPL', weight: 0.5 },
        { id: '2', ticker: '', weight: 0.5 },
      ];
      const balanced = balanceWeights(rows);
      expect(balanced[0].weight).toBeCloseTo(1.0, 9);
      expect(balanced[1].weight).toBeCloseTo(0, 9);
    });

    it('handles single ticker', () => {
      const rows = [{ id: '1', ticker: 'AAPL', weight: 0.5 }];
      const balanced = balanceWeights(rows);
      expect(balanced[0].weight).toBeCloseTo(1.0, 9);
    });
  });

  describe('validateForm', () => {
    const validRows = [
      { id: '1', ticker: 'AAPL', weight: 0.35 },
      { id: '2', ticker: 'MSFT', weight: 0.30 },
      { id: '3', ticker: 'TLT', weight: 0.20 },
      { id: '4', ticker: 'GLD', weight: 0.15 },
    ];

    it('passes with valid portfolio', () => {
      const result = validateForm(validRows, DEFAULT_SIMULATION_PARAMS);
      expect(result.isValid).toBe(true);
      expect(result.errors).toHaveLength(0);
    });

    it('fails when weights do not total 100%', () => {
      const rows = [
        { id: '1', ticker: 'AAPL', weight: 0.5 },
        { id: '2', ticker: 'MSFT', weight: 0.3 },
      ];
      const result = validateForm(rows, DEFAULT_SIMULATION_PARAMS);
      expect(result.isValid).toBe(false);
      expect(result.errors.some(e => e.includes('Weights must total 100%'))).toBe(true);
    });

    it('fails with empty ticker', () => {
      const rows = [
        { id: '1', ticker: 'AAPL', weight: 0.5 },
        { id: '2', ticker: '', weight: 0.5 },
      ];
      const result = validateForm(rows, DEFAULT_SIMULATION_PARAMS);
      expect(result.isValid).toBe(false);
      expect(result.errors.some(e => e.includes('ticker fields must be filled'))).toBe(true);
    });

    it('fails with duplicate tickers', () => {
      const rows = [
        { id: '1', ticker: 'AAPL', weight: 0.5 },
        { id: '2', ticker: 'aapl', weight: 0.5 },
      ];
      const result = validateForm(rows, DEFAULT_SIMULATION_PARAMS);
      expect(result.isValid).toBe(false);
      expect(result.errors.some(e => e.includes('Duplicate tickers'))).toBe(true);
    });

    it('fails when horizon out of bounds', () => {
      const params = { ...DEFAULT_SIMULATION_PARAMS, horizon_days: 0 };
      const result = validateForm(validRows, params);
      expect(result.isValid).toBe(false);
      expect(result.errors.some(e => e.includes('Horizon'))).toBe(true);
    });

    it('fails when paths out of bounds', () => {
      const params = { ...DEFAULT_SIMULATION_PARAMS, n_paths: 500 };
      const result = validateForm(validRows, params);
      expect(result.isValid).toBe(false);
      expect(result.errors.some(e => e.includes('Paths'))).toBe(true);
    });

    it('fails when Student-t df <= 2', () => {
      const params = {
        ...DEFAULT_SIMULATION_PARAMS,
        distribution: { ...DEFAULT_SIMULATION_PARAMS.distribution, kind: 'student_t', df: 2 },
      };
      const result = validateForm(validRows, params);
      expect(result.isValid).toBe(false);
      expect(result.errors.some(e => e.includes('degrees of freedom'))).toBe(true);
    });

    it('fails when jump params out of bounds', () => {
      const params = {
        ...DEFAULT_SIMULATION_PARAMS,
        distribution: {
          ...DEFAULT_SIMULATION_PARAMS.distribution,
          kind: 'jump',
          jump: { lam: 15, mu_j: -0.1, sigma_j: 0.08 },
        },
      };
      const result = validateForm(validRows, params);
      expect(result.isValid).toBe(false);
      expect(result.errors.some(e => e.includes('lambda'))).toBe(true);
    });
  });
});