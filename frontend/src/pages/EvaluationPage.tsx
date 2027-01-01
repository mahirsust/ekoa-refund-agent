import { useEffect, useState } from 'react'
import { getEvalRun, listEvalRuns } from '../api/client'
import { RETRIEVAL_LABELS } from '../api/types'
import type {
  Category,
  ItemResult,
  JudgeMetric,
  JudgeSummary,
  MetricSet,
  RunReport,
  RunSummary,
} from '../api/types'
import { useUnauthorizedRedirect } from '../auth/useUnauthorizedRedirect'

const CATEGORIES: { key: Category; label: string }[] = [
  { key: 'single_fact', label: 'Single fact' },
  { key: 'multi_hop', label: 'Multi-hop' },
  { key: 'exact_identifier', label: 'Exact identifier' },
  { key: 'paraphrase', label: 'Paraphrase' },
  { key: 'unanswerable', label: 'Unanswerable' },
  { key: 'permission_restricted', label: 'Permission-restricted' },
  { key: 'superseded', label: 'Superseded version' },
]
const CATEGORY_LABEL = Object.fromEntries(CATEGORIES.map((c) => [c.key, c.label]))

const ROLE_LABELS: Record<string, string> = {
  employee: 'Employee',
  support_agent: 'Support agent',
  finance_manager: 'Finance manager',
  admin: 'Admin',
}

const MONTHS = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec']

// Run IDs are UTC timestamps (20261231T120000Z); parse the string so the time zone of
// the browser never shifts the date.
function runParts(runId: string) {
  return {
    y: runId.slice(0, 4),
    m: runId.slice(4, 6),
    d: runId.slice(6, 8),
    time: `${runId.slice(9, 11)}:${runId.slice(11, 13)}`,
  }
}

function runOption(runId: string): string {
  const { y, m, d, time } = runParts(runId)
  return `${y}-${m}-${d} ${time} UTC`
}

function runDate(runId: string): string {
  const { y, m, d, time } = runParts(runId)
  return `${Number(d)} ${MONTHS[Number(m) - 1]} ${y} at ${time} UTC`
}

const pct = (x: number | null | undefined) => (x == null ? 'n/a' : `${Math.round(x * 100)}%`)
const dec = (x: number | null | undefined) => (x == null ? 'n/a' : x.toFixed(2))

function failureReasons(item: ItemResult): string[] {
  const reasons: string[] = []
  if (item.metrics && item.metrics.hit['5'] === 0) reasons.push('nothing relevant in the top 5')
  if (item.acl_leaks > 0) reasons.push(`${item.acl_leaks} restricted chunk(s) retrieved`)
  if (item.answer && !item.answer.refusal_correct) {
    reasons.push(item.answer.declined ? 'declined an answerable question' : 'answered instead of declining')
  }
  return reasons
}

function Figure({ label, value, alarm }: { label: string; value: string; alarm?: boolean }) {
  return (
    <li className={`rounded-md border bg-panel px-4 py-3 ${alarm ? 'border-danger' : 'border-rule'}`}>
      <span className="block text-sm text-muted">{label}</span>
      <span
        data-value
        className={`block font-serif text-3xl font-semibold tabular-nums ${alarm ? 'text-danger' : 'text-ink'}`}
      >
        {value}
      </span>
      {alarm && <span className="block text-xs font-semibold text-danger">must be 0</span>}
    </li>
  )
}

const JUDGE_METRICS: { key: JudgeMetric; label: string }[] = [
  { key: 'faithfulness', label: 'Faithfulness' },
  { key: 'answer_accuracy', label: 'Answer accuracy' },
  { key: 'response_relevancy', label: 'Response relevancy' },
]

function AnswerQuality({ judge, model }: { judge: JudgeSummary; model: string | null }) {
  const cal = judge.calibration
  const unscored = JUDGE_METRICS.filter((m) => judge.missing[m.key] > 0)
  return (
    <>
      <h2 className="mt-10 font-serif text-xl font-semibold text-ink">Answer quality</h2>
      <p className="mt-1 max-w-[68ch] text-sm text-muted">
        {`Judged by ${model ?? 'an unnamed model'} over ${judge.n_judged} answered questions.`}
      </p>
      <p className="mt-1 max-w-[68ch] text-sm text-muted">
        {cal
          ? `Judge agrees with your labels on ${pct(cal.agreement)} of ${cal.n - cal.judge_missing} answers.`
          : 'Judge not calibrated yet.'}
      </p>
      <ul aria-label="Answer quality" className="mt-4 grid grid-cols-2 gap-3 sm:grid-cols-3">
        {JUDGE_METRICS.map((m) => (
          <Figure key={m.key} label={m.label} value={pct(judge[m.key])} />
        ))}
      </ul>
      {unscored.length > 0 && (
        <p className="mt-3 text-sm text-muted">
          {unscored
            .map((m) => {
              const n = judge.missing[m.key]
              return `${n} ${n === 1 ? 'answer' : 'answers'} could not be scored for ${m.label.toLowerCase()}`
            })
            .join('; ')}
          .
        </p>
      )}
    </>
  )
}

function CategoryRow({ label, metrics }: { label: string; metrics: MetricSet | undefined }) {
  const n = metrics?.n ?? 0
  const cell = 'py-2 pr-4 text-right tabular-nums'
  return (
    <tr className="border-b border-rule">
      <th scope="row" className="py-2 pr-4 font-normal text-ink">
        {label}
      </th>
      <td className={cell}>{n}</td>
      {n === 0 || !metrics ? (
        <>
          <td className={`${cell} text-muted`}>—</td>
          <td className={`${cell} text-muted`}>—</td>
          <td className={`${cell} text-muted`}>—</td>
          <td className={`${cell} text-muted`}>—</td>
        </>
      ) : (
        <>
          <td className={cell}>{pct(metrics.hit['5'])}</td>
          <td className={cell}>{pct(metrics.recall['5'])}</td>
          <td className={cell}>{dec(metrics.mrr)}</td>
          <td className={cell}>{dec(metrics.ndcg['5'])}</td>
        </>
      )}
    </tr>
  )
}

function Failure({ item }: { item: ItemResult }) {
  return (
    <li className="rounded-md border border-rule bg-panel">
      <details className="group">
        <summary className="cursor-pointer list-none px-4 py-3 focus-visible:outline-2 focus-visible:outline-accent">
          <span className="font-serif text-lg text-ink">{item.question}</span>
          <span className="mt-0.5 block text-sm text-muted">
            {`${ROLE_LABELS[item.role] ?? item.role}, ${CATEGORY_LABEL[item.category] ?? item.category}: ${failureReasons(item).join('; ')}`}
          </span>
        </summary>
        {item.judge && (
          <p className="border-t border-rule px-4 py-3 text-sm text-ink">
            {`Judge: faithfulness ${pct(item.judge.faithfulness)}, answer accuracy ${pct(item.judge.answer_accuracy)}, relevancy ${pct(item.judge.response_relevancy)}`}
          </p>
        )}
        <div className="grid gap-6 border-t border-rule px-4 py-4 md:grid-cols-2">
          <section aria-label="Expected">
            <h3 className="text-sm font-semibold text-ink">Expected</h3>
            {item.expected.length === 0 ? (
              <p className="mt-2 text-sm text-muted">A decline: no document should answer this.</p>
            ) : (
              <ul className="mt-2 space-y-3">
                {item.expected.map((p) => (
                  <li key={`${p.doc_id}:${p.version}:${p.quote}`}>
                    <p className="text-xs text-muted">
                      {`${p.doc_id} ${p.version}, ${p.clause_ids.join(', ')}${p.relevance === 1 ? ' (partly answers it)' : ''}`}
                    </p>
                    <blockquote className="mt-1 font-serif text-[0.95rem] leading-relaxed text-ink">
                      {p.quote}
                    </blockquote>
                  </li>
                ))}
              </ul>
            )}
          </section>
          <section aria-label="Retrieved (top 5)">
            <h3 className="text-sm font-semibold text-ink">Retrieved (top 5)</h3>
            {item.retrieved.length === 0 ? (
              <p className="mt-2 text-sm text-muted">Nothing was retrieved.</p>
            ) : (
              <ol className="mt-2 space-y-3">
                {item.retrieved.slice(0, 5).map((r, i) => (
                  <li
                    key={`${r.doc_id}:${r.version}:${r.clause_id}`}
                    className={r.relevance > 0 ? 'border-l-2 border-highlight-edge pl-3' : 'pl-3.5'}
                  >
                    <p className="text-xs text-muted">
                      {`${i + 1}. ${r.doc_id} ${r.version}, ${r.clause_id}, p. ${r.page_start}, score ${r.score.toFixed(3)}`}
                      {r.relevance > 0 && (
                        <span className="ml-2 font-semibold text-ink">
                          {r.relevance === 2 ? 'relevant' : 'partly relevant'}
                        </span>
                      )}
                    </p>
                    <p className="mt-1 line-clamp-3 text-sm text-ink">{r.text}</p>
                  </li>
                ))}
              </ol>
            )}
          </section>
        </div>
      </details>
    </li>
  )
}

export function EvaluationPage() {
  const handleUnauthorized = useUnauthorizedRedirect()
  const [runs, setRuns] = useState<RunSummary[] | null>(null)
  const [selected, setSelected] = useState<string | null>(null)
  const [report, setReport] = useState<RunReport | null>(null)
  const [error, setError] = useState<string | null>(null)

  useEffect(() => {
    let ignore = false
    listEvalRuns()
      .then((list) => {
        if (ignore) return
        setRuns(list)
        setSelected(list[0]?.run_id ?? null)
      })
      .catch((err: unknown) => {
        if (ignore || handleUnauthorized(err)) return
        setError(err instanceof Error ? err.message : 'Could not load evaluation runs.')
      })
    return () => {
      ignore = true
    }
  }, [handleUnauthorized])

  useEffect(() => {
    if (!selected) return
    let ignore = false
    getEvalRun(selected)
      .then((r) => {
        if (!ignore) setReport(r)
      })
      .catch((err: unknown) => {
        if (ignore || handleUnauthorized(err)) return
        setReport(null)
        setError(err instanceof Error ? err.message : 'Could not load this run.')
      })
    return () => {
      ignore = true
    }
  }, [selected, handleUnauthorized])

  const summary = report?.summary
  const failures = report?.items.filter((i) => i.failed) ?? []

  return (
    <main className="mx-auto max-w-6xl px-6 py-8">
      <div className="flex flex-wrap items-end justify-between gap-4">
        <div>
          <h1 className="font-serif text-3xl font-semibold tracking-tight text-ink">Evaluation</h1>
          <p className="mt-1 max-w-[68ch] text-muted">
            How well retrieval finds the clauses that answer each golden question.
          </p>
        </div>
        {runs && runs.length > 0 && (
          <div>
            <label htmlFor="run" className="block text-sm font-semibold text-ink">
              Run
            </label>
            <select
              id="run"
              value={selected ?? ''}
              onChange={(e) => {
                setError(null)
                setSelected(e.currentTarget.value)
              }}
              className="mt-1 rounded-md border border-rule bg-panel px-3 py-2 text-sm text-ink focus-visible:outline-2 focus-visible:outline-accent"
            >
              {runs.map((r) => (
                <option key={r.run_id} value={r.run_id}>
                  {`${runOption(r.run_id)}, ${RETRIEVAL_LABELS[r.retrieval]}`}
                </option>
              ))}
            </select>
          </div>
        )}
      </div>

      {error && (
        <p role="alert" className="mt-6 rounded-md border border-danger/40 bg-danger/5 px-4 py-3 text-sm text-danger">
          {error}
        </p>
      )}

      {runs && runs.length === 0 && (
        <p className="mt-8 max-w-[68ch] text-muted">
          No evaluation runs yet. Run <code className="rounded bg-panel px-1.5 py-0.5 text-ink">uv run python -m app.eval.run</code>{' '}
          from the repo root, then reload this page.
        </p>
      )}

      {report && summary && (
        <>
          <p className="mt-6 max-w-[80ch] text-sm text-muted">
            {`Run on ${runDate(report.run_id)} with ${report.config.embed_model} embeddings, ${RETRIEVAL_LABELS[report.config.retrieval]} retrieval`}
            {report.config.chat_model ? ` and ${report.config.chat_model} answers` : ''}
            {`, k = ${report.config.k_values.join(', ')}, over ${report.items.length} questions (${summary.overall.n} answerable).`}
          </p>

          <ul aria-label="Headline results" className="mt-4 grid grid-cols-2 gap-3 sm:grid-cols-3 lg:grid-cols-4">
            <Figure label="Hit@5" value={pct(summary.overall.hit['5'])} />
            <Figure label="Recall@5" value={pct(summary.overall.recall['5'])} />
            <Figure label="MRR" value={dec(summary.overall.mrr)} />
            <Figure label="nDCG@5" value={dec(summary.overall.ndcg['5'])} />
            <Figure label="ACL leaks" value={String(summary.acl_leaks)} alarm={summary.acl_leaks > 0} />
            <Figure label="Stale hits" value={String(summary.stale_hits)} />
            {summary.latency && (
              <Figure label="p95 retrieval" value={`${Math.round(summary.latency.p95_ms)} ms`} />
            )}
            {summary.answers && (
              <>
                <Figure label="Correct refusals" value={pct(summary.answers.correct_refusal_rate)} />
                <Figure label="False refusals" value={pct(summary.answers.false_refusal_rate)} />
              </>
            )}
          </ul>

          {summary.judge && <AnswerQuality judge={summary.judge} model={report.config.judge_model} />}

          <h2 className="mt-10 font-serif text-xl font-semibold text-ink">By category</h2>
          <table className="mt-3 w-full border-collapse text-left text-sm">
            <caption className="sr-only">Results by category</caption>
            <thead className="border-b border-rule text-muted">
              <tr>
                <th scope="col" className="py-2 pr-4 font-semibold">Category</th>
                <th scope="col" className="py-2 pr-4 text-right font-semibold">Answerable</th>
                <th scope="col" className="py-2 pr-4 text-right font-semibold">Hit@5</th>
                <th scope="col" className="py-2 pr-4 text-right font-semibold">Recall@5</th>
                <th scope="col" className="py-2 pr-4 text-right font-semibold">MRR</th>
                <th scope="col" className="py-2 pr-4 text-right font-semibold">nDCG@5</th>
              </tr>
            </thead>
            <tbody>
              {CATEGORIES.map((c) => (
                <CategoryRow key={c.key} label={c.label} metrics={summary.by_category[c.key]} />
              ))}
            </tbody>
          </table>

          <h2 className="mt-10 font-serif text-xl font-semibold text-ink">Failures</h2>
          {failures.length === 0 ? (
            <p className="mt-3 text-muted">No failures in this run.</p>
          ) : (
            <ul aria-label="Failures" className="mt-3 space-y-3">
              {failures.map((item) => (
                <Failure key={item.id} item={item} />
              ))}
            </ul>
          )}
        </>
      )}
    </main>
  )
}
