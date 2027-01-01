import { screen, within } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { http, HttpResponse } from 'msw'
import { describe, expect, it } from 'vitest'
import { AppRoutes } from '../App'
import { latestRun, makeReport, olderRun, summaryOf } from '../test/handlers'
import { renderWithSession } from '../test/renderWithSession'
import { server } from '../test/setup'
import type { CalibrationSummary, RunReport } from '../api/types'

const NO_MISSING = { faithfulness: 0, answer_accuracy: 0, response_relevancy: 0 }
const CALIBRATION: CalibrationSummary = {
  created_at: '2027-01-02T09:00:00+00:00',
  judge_model: 'llama3.1:8b',
  labels_sha256: 'a'.repeat(64),
  n: 30,
  agreement: 0.83,
  judge_yes_human_no: 3,
  judge_no_human_yes: 2,
  judge_missing: 0,
}

function judgedRun(calibration: CalibrationSummary | null, missing = NO_MISSING): RunReport {
  const run = makeReport(
    '20270102T100000Z',
    {
      judge: {
        n_judged: 25,
        faithfulness: 0.9,
        answer_accuracy: 0.75,
        response_relevancy: 0.876,
        missing,
        calibration,
      },
    },
    { judge_model: 'llama3.1:8b' },
  )
  run.items[0].judge = {
    faithfulness: 1,
    statements: [],
    answer_accuracy: 0.5,
    response_relevancy: 0.81,
  }
  return run
}

function serve(run: RunReport) {
  server.use(
    http.get('*/api/eval/runs', () => HttpResponse.json([summaryOf(run)])),
    http.get('*/api/eval/runs/:runId', () => HttpResponse.json(run)),
  )
}

function judgeFigure(label: string): string {
  const figures = screen.getByRole('list', { name: 'Answer quality' })
  const term = within(figures).getByText(label)
  return term.parentElement?.querySelector('[data-value]')?.textContent ?? ''
}

function figure(label: string): string {
  const figures = screen.getByRole('list', { name: 'Headline results' })
  const term = within(figures).getByText(label)
  return term.parentElement?.querySelector('[data-value]')?.textContent ?? ''
}

describe('EvaluationPage', () => {
  it('shows judged answer quality with the judge and its calibration', async () => {
    serve(judgedRun(CALIBRATION))
    renderWithSession(<AppRoutes />, { role: 'admin', route: '/evaluation' })

    expect(await screen.findByRole('heading', { name: 'Answer quality' })).toBeInTheDocument()
    expect(screen.getByText(/Judged by llama3\.1:8b over 25 answered questions/)).toBeInTheDocument()
    expect(judgeFigure('Faithfulness')).toBe('90%')
    expect(judgeFigure('Answer accuracy')).toBe('75%')
    expect(judgeFigure('Response relevancy')).toBe('88%')
    expect(screen.getByText('Judge agrees with your labels on 83% of 30 answers.')).toBeInTheDocument()
  })

  it('says when the judge is not calibrated', async () => {
    serve(judgedRun(null))
    renderWithSession(<AppRoutes />, { role: 'admin', route: '/evaluation' })

    expect(await screen.findByText('Judge not calibrated yet.')).toBeInTheDocument()
  })

  it('says how many answers the judge could not score', async () => {
    serve(judgedRun(null, { faithfulness: 2, answer_accuracy: 1, response_relevancy: 0 }))
    renderWithSession(<AppRoutes />, { role: 'admin', route: '/evaluation' })

    expect(await screen.findByText(/2 answers could not be scored for faithfulness/)).toBeInTheDocument()
    expect(screen.getByText(/1 answer could not be scored for answer accuracy/)).toBeInTheDocument()
    expect(screen.queryByText(/for response relevancy/)).not.toBeInTheDocument()
  })

  it('shows judge scores in a failure\'s details', async () => {
    serve(judgedRun(CALIBRATION))
    renderWithSession(<AppRoutes />, { role: 'admin', route: '/evaluation' })
    const failures = await screen.findByRole('list', { name: 'Failures' })

    const item = within(failures).getByText('What is the return policy of a product?')
    await userEvent.setup().click(item)

    const details = item.closest('details') as HTMLElement
    expect(within(details).getByText(/Judge: faithfulness 100%, answer accuracy 50%, relevancy 81%/)).toBeInTheDocument()
  })

  it('shows no answer quality section for runs without a judge', async () => {
    renderWithSession(<AppRoutes />, { role: 'admin', route: '/evaluation' })
    await screen.findByText(/bge-m3/)

    expect(screen.queryByRole('heading', { name: 'Answer quality' })).not.toBeInTheDocument()
  })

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
