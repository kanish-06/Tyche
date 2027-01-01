import { expect, test } from '@playwright/test';

test.describe('Stage 6 exit gate', () => {
  test('builds a 4-asset portfolio, runs a CPU fixture simulation, and fits mobile', async ({
    page,
  }) => {
    const consoleErrors: string[] = [];
    const pageErrors: string[] = [];
    const externalRequests: string[] = [];
    const simulatePayloads: Array<{ device?: string; n_paths?: number; seed?: number }> = [];

    page.on('console', message => {
      if (message.type() === 'error') {
        consoleErrors.push(message.text());
      }
    });
    page.on('pageerror', error => {
      pageErrors.push(error.message);
    });
    page.on('request', request => {
      const url = new URL(request.url());
      if (
        url.protocol !== 'data:' &&
        url.protocol !== 'blob:' &&
        url.hostname !== 'localhost' &&
        url.hostname !== '127.0.0.1'
      ) {
        externalRequests.push(request.url());
      }
      if (request.method() === 'POST' && url.pathname === '/simulate') {
        simulatePayloads.push(
          request.postDataJSON() as { device?: string; n_paths?: number; seed?: number }
        );
      }
    });

    await page.setViewportSize({ width: 1440, height: 900 });
    await page.goto('/');

    await expect(page.getByTestId('empty-state')).toBeVisible();
    await page.getByRole('button', { name: 'Load sample portfolio' }).click();

    const tickerInputs = page.locator('input[id^="ticker-"]');
    await expect(tickerInputs).toHaveCount(4);
    const tickers = await tickerInputs.evaluateAll(elements =>
      elements.map(element => (element as HTMLInputElement).value)
    );
    expect(tickers).toEqual(['AAPL', 'MSFT', 'TLT', 'GLD']);

    const weightInputs = page.locator('input[id^="weight-"]');
    const weights = await weightInputs.evaluateAll(elements =>
      elements.map(element => Number((element as HTMLInputElement).value))
    );
    expect(weights).toEqual([35, 30, 20, 15]);
    expect(weights.reduce((sum, weight) => sum + weight, 0)).toBe(100);
    await expect(page.locator('.tyche-total-weight')).toContainText('100.00%');

    // Deterministic CPU run against offline fixture data.
    await page.locator('#device').selectOption('cpu');
    await page.locator('#n_paths').fill('10000');
    await page.locator('#seed').fill('42');
    await page.locator('#horizon_days').fill('60');

    await expect(page.getByRole('button', { name: 'Run Simulation' })).toBeEnabled();
    await page.getByRole('button', { name: 'Run Simulation' }).click();

    await expect(page.locator('.tyche-results')).toBeVisible({ timeout: 30_000 });
    await expect(page.getByTestId('simulation-skeleton')).toHaveCount(0);

    expect(simulatePayloads).toHaveLength(1);
    expect(simulatePayloads[0].device).toBe('cpu');
    expect(simulatePayloads[0].n_paths).toBe(10_000);
    expect(simulatePayloads[0].seed).toBe(42);

    // Risk metrics.
    const metricCards = page.locator('.tyche-metric-card');
    await expect(metricCards).toHaveCount(12);
    const metricTexts = await metricCards.allTextContents();
    for (const text of metricTexts) {
      expect(text).not.toContain('—');
      expect(text).toMatch(/\$[\d,]+\.\d{2}|[\d.]+%/);
    }

    // Telemetry CPU badge and fixture provenance.
    await expect(page.getByTestId('telemetry-bar')).toBeVisible();
    const deviceBadge = page.getByTestId('telemetry-device-badge');
    await expect(deviceBadge).toHaveText('CPU');
    await expect(deviceBadge).toHaveAttribute('data-device', 'cpu');
    await expect(page.getByTestId('telemetry-source')).toHaveAttribute('data-source', 'synthetic');

    // Fan chart and loss histogram render canvases.
    const fanChart = page.getByRole('img', { name: 'Portfolio Value Fan Chart' });
    await expect(fanChart).toBeVisible();
    await expect(fanChart.locator('canvas')).toHaveCount(1);
    const fanBox = await fanChart.boundingBox();
    expect(fanBox?.width ?? 0).toBeGreaterThan(200);
    expect(fanBox?.height ?? 0).toBeGreaterThan(200);

    const histogram = page.getByRole('img', { name: 'Loss Distribution' });
    await expect(histogram).toBeVisible();
    await expect(histogram.locator('canvas')).toHaveCount(1);
    const histogramBox = await histogram.boundingBox();
    expect(histogramBox?.width ?? 0).toBeGreaterThan(200);
    expect(histogramBox?.height ?? 0).toBeGreaterThan(200);

    // Offline E2E: no external requests and no console/unhandled errors.
    expect(externalRequests).toEqual([]);
    expect(pageErrors).toEqual([]);
    expect(consoleErrors).toEqual([]);

    // Mobile 390px: no horizontal overflow with results rendered.
    await page.setViewportSize({ width: 390, height: 844 });
    await expect
      .poll(async () =>
        page.evaluate(() => ({
          documentWidth: document.documentElement.scrollWidth,
          bodyWidth: document.body.scrollWidth,
          viewportWidth: window.innerWidth,
        }))
      )
      .toMatchObject({
        documentWidth: 390,
        bodyWidth: 390,
        viewportWidth: 390,
      });

    await expect(page.locator('.tyche-results')).toBeVisible();
    expect(pageErrors).toEqual([]);
    expect(consoleErrors).toEqual([]);
  });
});
