// Hand-written mirrors of the backend's JSON shapes (generated from OpenAPI in a later slice).

export type Role = 'employee' | 'support_agent' | 'finance_manager' | 'admin'

export interface User {
  username: string
  display_name: string
  role: Role
}

export interface Citation {
  n: number
  chunk_id: string
  clause_id: string
  doc_title: string
  version: string
  section_path: string[]
  page_start: number
  page_end: number
  text: string
}

export interface ChatResponse {
  answer: string
  declined: boolean
  intent: 'question' | 'action'
  citations: Citation[]
}

export interface LoginResponse {
  access_token: string
  token_type: 'bearer'
  user: User
}

export interface IngestResult {
  doc_id: string
  version: string
  chunks_indexed: number
}

export interface DocumentSummary {
  doc_id: string
  title: string
  version: string
  is_current: boolean
  allowed_roles: string[]
  chunk_count: number
}

// Evaluation reports (backend/app/eval/report.py). Dicts keyed by k arrive with string
// keys: `hit["5"]`.
export type Category =
  | 'single_fact'
  | 'multi_hop'
  | 'exact_identifier'
  | 'paraphrase'
  | 'unanswerable'
  | 'permission_restricted'
  | 'superseded'

export type ByK = Record<string, number>

export interface MetricSet {
  n: number
  hit: ByK
  precision: ByK
  recall: ByK
  ndcg: ByK
  mrr: number
}

export interface AnswerSummary {
  correct_refusal_rate: number | null
  false_refusal_rate: number | null
  cite_match_rate: number | null
}

export type RetrievalMode = 'dense' | 'bm25' | 'rrf' | 'dbsf' | 'rrf_rerank'

export const RETRIEVAL_LABELS: Record<RetrievalMode, string> = {
  dense: 'Dense only',
  bm25: 'BM25 only',
  rrf: 'Hybrid (RRF)',
  dbsf: 'Hybrid (DBSF)',
  rrf_rerank: 'Hybrid + rerank',
}

export interface Latency {
  p50_ms: number
  p95_ms: number
}

export interface JudgeScores {
  faithfulness: number | null
  statements: { statement: string; supported: boolean }[]
  answer_accuracy: number | null
  response_relevancy: number | null
}

export type JudgeMetric = 'faithfulness' | 'answer_accuracy' | 'response_relevancy'

export interface CalibrationSummary {
  created_at: string
  judge_model: string
  labels_sha256: string
  n: number
  agreement: number
  judge_yes_human_no: number
  judge_no_human_yes: number
  judge_missing: number
}

export interface JudgeSummary {
  n_judged: number
  faithfulness: number | null
  answer_accuracy: number | null
  response_relevancy: number | null
  missing: Record<JudgeMetric, number>
  calibration: CalibrationSummary | null
}

export interface RunSummary {
  run_id: string
  created_at: string
  n_items: number
  retrieval: RetrievalMode
  hit_at_5: number
  recall_at_5: number
  mrr: number
  ndcg_at_5: number
  acl_leaks: number
  has_answers: boolean
  has_judge?: boolean
}

export interface RetrievedRow {
  doc_id: string
  version: string
  clause_id: string
  page_start: number
  score: number
  relevance: number
  text: string
}

export interface ExpectedPassage {
  doc_id: string
  version: string
  quote: string
  relevance: number
  clause_ids: string[]
}

export interface ItemResult {
  id: string
  question: string
  role: string
  category: Category
  answerable: boolean
  expected: ExpectedPassage[]
  retrieved: RetrievedRow[]
  metrics: Omit<MetricSet, 'n'> | null
  acl_leaks: number
  stale_hits: number
  answer: {
    declined: boolean
    cited_doc_ids: string[]
    refusal_correct: boolean
    cites_ok: boolean
    text?: string | null
  } | null
  failed: boolean
  judge?: JudgeScores | null
}

export interface RunReport {
  run_id: string
  created_at: string
  config: {
    embed_model: string
    chat_model: string | null
    retrieval: RetrievalMode
    reranker_model: string | null
    judge_model: string | null
    prefetch_limit: number
    k_values: number[]
    collection: string
  }
  inputs: { golden_sha256: string; corpus_sha256: Record<string, string> }
  summary: {
    overall: MetricSet
    by_category: Record<string, MetricSet>
    acl_leaks: number
    stale_hits: number
    answers: AnswerSummary | null
    latency?: Latency | null
    judge?: JudgeSummary | null
  }
  items: ItemResult[]
}
