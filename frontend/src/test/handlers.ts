import { http, HttpResponse } from 'msw'
import type {
  ChatResponse,
  Citation,
  DocumentSummary,
  IngestResult,
  LoginResponse,
  MetricSet,
  Role,
  RunReport,
  RunSummary,
} from '../api/types'

export const evidenceCitation: Citation = {
  n: 1,
  chunk_id: 'c-34',
  clause_id: '§3.4',
  doc_title: 'Refund Policy',
  version: 'v3',
  section_path: ['§3 Damaged items', '§3.4 Evidence'],
  page_start: 1,
  page_end: 1,
  text: 'Refunds for damaged items require a photo of the damage taken within 7 days of delivery.',
}

export const windowCitation: Citation = {
  n: 2,
  chunk_id: 'c-21',
  clause_id: '§2.1',
  doc_title: 'Refund Policy',
  version: 'v3',
  section_path: ['§2 Refund window', '§2.1 Standard window'],
  page_start: 1,
  page_end: 2,
  text: 'Customers may request a refund within 30 days of the delivery date.',
}

export const citedAnswer: ChatResponse = {
  answer: 'Damaged items need a photo taken within 7 days of delivery [1]. The window is 30 days [2].',
  declined: false,
  intent: 'question',
  citations: [evidenceCitation, windowCitation],
}

export const declinedAnswer: ChatResponse = {
  answer: "I couldn't find this in the documents you have access to.",
  declined: true,
  intent: 'question',
  citations: [],
}

const DISPLAY: Record<Role, string> = {
  employee: 'Employee',
  support_agent: 'Support agent',
  finance_manager: 'Finance manager',
  admin: 'Admin',
}

export const policyDoc: DocumentSummary = {
  doc_id: 'refund-policy',
  title: 'Refund Policy',
  version: 'v3',
  is_current: true,
  allowed_roles: ['employee', 'support_agent', 'finance_manager', 'admin'],
  chunk_count: 15,
}

export const financeDoc: DocumentSummary = {
  doc_id: 'finance-refund-controls',
  title: 'Finance Refund Controls',
  version: 'v1',
  is_current: true,
  allowed_roles: ['finance_manager', 'admin'],
  chunk_count: 6,
}

const metrics = (hit5: number, mrr: number, n = 3): MetricSet => ({
  n,
  hit: { '3': hit5, '5': hit5, '10': 1 },
  precision: { '3': 0.3, '5': 0.25, '10': 0.15 },
  recall: { '3': hit5, '5': hit5, '10': 1 },
  ndcg: { '3': 0.6, '5': 0.64, '10': 0.7 },
  mrr,
})

const itemMetrics = (hit5: number, mrr: number): Omit<MetricSet, 'n'> => {
  const { hit, precision, recall, ndcg } = metrics(hit5, mrr)
  return { hit, precision, recall, ndcg, mrr }
}

const EMPTY: MetricSet = { n: 0, hit: {}, precision: {}, recall: {}, ndcg: {}, mrr: 0 }

export function makeReport(
  runId: string,
  overrides: Partial<RunReport['summary']> = {},
  config: Partial<RunReport['config']> = {},
): RunReport {
  return {
    run_id: runId,
    created_at: `${runId.slice(0, 4)}-${runId.slice(4, 6)}-${runId.slice(6, 8)}T12:00:00+00:00`,
    config: {
      embed_model: 'bge-m3',
      chat_model: 'qwen2.5:3b-instruct',
      retrieval: 'rrf',
      reranker_model: null,
      judge_model: null,
      prefetch_limit: 20,
      k_values: [3, 5, 10],
      collection: 'ekoa_chunks_eval',
      ...config,
    },
    inputs: { golden_sha256: '0'.repeat(64), corpus_sha256: {} },
    summary: {
      overall: metrics(0.83, 0.71),
      by_category: {
        single_fact: metrics(1, 1, 1),
        paraphrase: metrics(0.5, 0.42, 2),
        unanswerable: EMPTY,
      },
      acl_leaks: 0,
      stale_hits: 0,
      answers: { correct_refusal_rate: 1, false_refusal_rate: 0.25, cite_match_rate: 0.9 },
      ...overrides,
    },
    items: [
      {
        id: 'pa-001',
        question: 'What is the return policy of a product?',
        role: 'employee',
        category: 'paraphrase',
        answerable: true,
        expected: [
          {
            doc_id: 'refund-policy',
            version: 'v3',
            quote: 'Customers may request a refund within 30 days of the delivery date.',
            relevance: 2,
            clause_ids: ['§2.1'],
          },
        ],
        retrieved: [
          {
            doc_id: 'refund-policy',
            version: 'v3',
            clause_id: '§3.3',
            page_start: 1,
            score: 0.5,
            relevance: 0,
            text: 'For a damaged item the customer may choose a replacement or a refund.',
          },
          {
            doc_id: 'returns-and-shipping',
            version: 'v1',
            clause_id: '§1.1',
            page_start: 2,
            score: 0.33,
            relevance: 1,
            text: 'To return a product, the customer starts a return from the order page.',
          },
        ],
        metrics: itemMetrics(0, 0.5),
        acl_leaks: 0,
        stale_hits: 0,
        answer: { declined: true, cited_doc_ids: [], refusal_correct: false, cites_ok: true },
        failed: true,
      },
      {
        id: 'sf-001',
        question: 'How long do customers have to request a refund?',
        role: 'employee',
        category: 'single_fact',
        answerable: true,
        expected: [],
        retrieved: [],
        metrics: itemMetrics(1, 1),
        acl_leaks: 0,
        stale_hits: 0,
        answer: null,
        failed: false,
      },
    ],
  }
}

export const latestRun = makeReport('20261231T120000Z')
export const olderRun = makeReport('20261230T090000Z', { overall: metrics(0.5, 0.4) })

export const summaryOf = (r: RunReport): RunSummary => ({
  run_id: r.run_id,
  created_at: r.created_at,
  n_items: r.items.length,
  retrieval: r.config.retrieval,
  hit_at_5: r.summary.overall.hit['5'],
  recall_at_5: r.summary.overall.recall['5'],
  mrr: r.summary.overall.mrr,
  ndcg_at_5: r.summary.overall.ndcg['5'],
  acl_leaks: r.summary.acl_leaks,
  has_answers: r.summary.answers !== null,
})

export const handlers = [
  http.post('*/api/chat', () => HttpResponse.json(citedAnswer)),
  http.post('*/api/auth/login', async ({ request }) => {
    const { username } = (await request.json()) as { username: Role }
    const body: LoginResponse = {
      access_token: `token-${username}`,
      token_type: 'bearer',
      user: { username, display_name: DISPLAY[username], role: username },
    }
    return HttpResponse.json(body)
  }),
  http.get('*/api/documents', () => HttpResponse.json([policyDoc])),
  http.get('*/api/eval/runs', () => HttpResponse.json([summaryOf(latestRun), summaryOf(olderRun)])),
  http.get('*/api/eval/runs/:runId', ({ params }) => {
    const run = [latestRun, olderRun].find((r) => r.run_id === params.runId)
    return run ? HttpResponse.json(run) : HttpResponse.json({ detail: 'Run not found' }, { status: 404 })
  }),
  http.post('*/api/documents', () => {
    const body: IngestResult = { doc_id: 'refund-policy', version: 'v3', chunks_indexed: 9 }
    return HttpResponse.json(body, { status: 201 })
  }),
]
