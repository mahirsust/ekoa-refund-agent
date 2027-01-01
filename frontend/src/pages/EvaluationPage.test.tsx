import { screen, within } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { http, HttpResponse } from 'msw'
import { describe, expect, it } from 'vitest'
import { AppRoutes } from '../App'
import { latestRun, makeReport, olderRun, summaryOf } from '../test/handlers'
import { renderWithSession } from '../test/renderWithSession'
import { server } from '../test/setup'

function figure(label: string): string {
  const figures = screen.getByRole('list', { name: 'Headline results' })
  const term = within(figures).getByText(label)
  return term.parentElement?.querySelector('[data-value]')?.textContent ?? ''
}

describe('EvaluationPage', () => {
  it('names each run\'s retrieval mode in the picker and the run line', async () => {
    const reranked = makeReport('20270101T120000Z', {}, { retrieval: 'rrf_rerank' })
    server.use(
      http.get('*/api/eval/runs', () => HttpResponse.json([summaryOf(reranked), summaryOf(latestRun)])),
      http.get('*/api/eval/runs/:runId', ({ params }) =>
        HttpResponse.json(params.runId === reranked.run_id ? reranked : latestRun),
      ),
    )
    renderWithSession(<AppRoutes />, { role: 'admin', route: '/evaluation' })

    expect(await screen.findByRole('option', { name: /Hybrid \+ rerank$/ })).toBeInTheDocument()
    expect(screen.getByRole('option', { name: /Hybrid \(RRF\)$/ })).toBeInTheDocument()
    expect(await screen.findByText(/Hybrid \+ rerank retrieval/)).toBeInTheDocument()
  })

  it('shows p95 retrieval latency when the run has it', async () => {
    const timed = makeReport('20270101T120000Z', { latency: { p50_ms: 80, p95_ms: 120.4 } })
    server.use(
      http.get('*/api/eval/runs', () => HttpResponse.json([summaryOf(timed)])),
      http.get('*/api/eval/runs/:runId', () => HttpResponse.json(timed)),
    )
    renderWithSession(<AppRoutes />, { role: 'admin', route: '/evaluation' })
    await screen.findByText(/bge-m3/)

    expect(figure('p95 retrieval')).toBe('120 ms')
  })

  it('shows no latency figure for runs without it', async () => {
    renderWithSession(<AppRoutes />, { role: 'admin', route: '/evaluation' })
    await screen.findByText(/bge-m3/)

    expect(screen.queryByText('p95 retrieval')).not.toBeInTheDocument()
    expect(screen.getByText(/Hybrid \(RRF\) retrieval/)).toBeInTheDocument()
  })

  it('shows the latest run headline numbers', async () => {
    renderWithSession(<AppRoutes />, { role: 'admin', route: '/evaluation' })

    expect(await screen.findByRole('heading', { name: 'Evaluation' })).toBeInTheDocument()
    expect(await screen.findByText(/bge-m3/)).toBeInTheDocument()
    expect(figure('Hit@5')).toBe('83%')
    expect(figure('Recall@5')).toBe('83%')
    expect(figure('MRR')).toBe('0.71')
    expect(figure('nDCG@5')).toBe('0.64')
    expect(figure('ACL leaks')).toBe('0')
    expect(figure('Correct refusals')).toBe('100%')
    expect(figure('False refusals')).toBe('25%')
    expect(screen.getByText(/qwen2\.5:3b-instruct/)).toBeInTheDocument()
  })

  it('switches runs from the picker', async () => {
    renderWithSession(<AppRoutes />, { role: 'admin', route: '/evaluation' })
    const picker = await screen.findByRole('combobox', { name: 'Run' })
    await screen.findByText(/bge-m3/)

    await userEvent.setup().selectOptions(picker, olderRun.run_id)

    expect(await screen.findByText(/30 Dec 2026/)).toBeInTheDocument()
    expect(figure('Hit@5')).toBe('50%')
  })

  it('lists failures with expected vs retrieved', async () => {
    renderWithSession(<AppRoutes />, { role: 'admin', route: '/evaluation' })
    const failures = await screen.findByRole('list', { name: 'Failures' })

    const item = within(failures).getByText('What is the return policy of a product?')
    await userEvent.setup().click(item)

    const details = item.closest('details')
    expect(details).not.toBeNull()
    const expected = within(details as HTMLElement).getByRole('region', { name: 'Expected' })
    expect(expected).toHaveTextContent('§2.1')
    expect(expected).toHaveTextContent('Customers may request a refund within 30 days')
    const retrieved = within(details as HTMLElement).getByRole('region', {
      name: 'Retrieved (top 5)',
    })
    expect(retrieved).toHaveTextContent('§3.3')
    expect(retrieved).toHaveTextContent('p. 2')
    // passing items are not listed
    expect(within(failures).queryByText(/How long do customers have/)).toBeNull()
  })

  it('flags ACL leaks', async () => {
    const leaky = makeReport('20261231T120000Z', { acl_leaks: 2 })
    server.use(
      http.get('*/api/eval/runs', () => HttpResponse.json([summaryOf(leaky)])),
      http.get('*/api/eval/runs/:runId', () => HttpResponse.json(leaky)),
    )
    renderWithSession(<AppRoutes />, { role: 'admin', route: '/evaluation' })

    await screen.findByText(/bge-m3/)

    expect(figure('ACL leaks')).toBe('2')
    expect(screen.getByText('must be 0')).toBeInTheDocument()
  })

  it('shows the empty state', async () => {
    server.use(http.get('*/api/eval/runs', () => HttpResponse.json([])))
    renderWithSession(<AppRoutes />, { role: 'admin', route: '/evaluation' })

    expect(await screen.findByText(/No evaluation runs yet/)).toBeInTheDocument()
    expect(screen.getByText('uv run python -m app.eval.run')).toBeInTheDocument()
  })

  it('shows dashes for categories with no answerable items', async () => {
    renderWithSession(<AppRoutes />, { role: 'admin', route: '/evaluation' })
    const table = await screen.findByRole('table', { name: 'Results by category' })

    const unanswerable = within(table).getByRole('row', { name: /Unanswerable/ })
    expect(within(unanswerable).getAllByText('—')).toHaveLength(4)
    const single = within(table).getByRole('row', { name: /Single fact/ })
    expect(single).toHaveTextContent('100%')
    expect(within(table).getAllByRole('row')).toHaveLength(8) // header + 7 categories
  })

  it('reports a failed load', async () => {
    server.use(
      http.get('*/api/eval/runs/:runId', () =>
        HttpResponse.json({ detail: 'Run not found' }, { status: 404 }),
      ),
    )
    renderWithSession(<AppRoutes />, { role: 'admin', route: '/evaluation' })

    expect(await screen.findByRole('alert')).toHaveTextContent('Run not found')
  })

  it('omits refusal figures for runs without answers', async () => {
    const noAnswers = makeReport(latestRun.run_id, { answers: null })
    server.use(http.get('*/api/eval/runs/:runId', () => HttpResponse.json(noAnswers)))
    renderWithSession(<AppRoutes />, { role: 'admin', route: '/evaluation' })

    await screen.findByText(/bge-m3/)

    expect(screen.queryByText('Correct refusals')).toBeNull()
  })
})
