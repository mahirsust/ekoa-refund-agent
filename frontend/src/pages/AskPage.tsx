import { type FormEvent, useState } from 'react'
import { askQuestion } from '../api/client'
import type { ChatResponse } from '../api/types'
import { useUnauthorizedRedirect } from '../auth/useUnauthorizedRedirect'
import { AnswerText } from '../components/AnswerText'
import { SourceList } from '../components/SourceList'

const MAX_QUESTION = 2000

export function AskPage() {
  const handleUnauthorized = useUnauthorizedRedirect()
  const [question, setQuestion] = useState('')
  const [pending, setPending] = useState(false)
  const [result, setResult] = useState<ChatResponse | null>(null)
  const [error, setError] = useState<string | null>(null)
  const [activeSource, setActiveSource] = useState<number | null>(null)

  const canAsk = question.trim().length > 0 && !pending

  async function onSubmit(event: FormEvent) {
    event.preventDefault()
    if (!canAsk) return
    setPending(true)
    setError(null)
    setActiveSource(null)
    try {
      setResult(await askQuestion(question.trim()))
    } catch (err) {
      if (handleUnauthorized(err)) return
      setResult(null)
      setError(err instanceof Error ? err.message : 'Something went wrong. Try again.')
    } finally {
      setPending(false)
    }
  }

  const citations = result && !result.declined ? result.citations : []

  return (
    <div className="mx-auto grid max-w-6xl gap-8 px-6 py-8 lg:grid-cols-[minmax(0,1fr)_22rem]">
      <section aria-label="Answer" className="min-w-0">
        <form onSubmit={onSubmit} className="flex gap-2">
          <input
            type="text"
            aria-label="Ask about refund policy"
            placeholder="Ask about refund policy…"
            value={question}
            maxLength={MAX_QUESTION}
            onChange={(e) => setQuestion(e.target.value)}
            className="min-w-0 flex-1 rounded-md border border-rule bg-panel px-4 py-3 text-base text-ink placeholder:text-muted focus:border-accent focus:outline-2 focus:outline-accent/30"
          />
          <button
            type="submit"
            disabled={!canAsk}
            aria-busy={pending}
            className="rounded-md bg-accent px-5 py-3 font-semibold text-white hover:bg-accent-deep focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-accent disabled:cursor-not-allowed disabled:opacity-40"
          >
            Ask
          </button>
        </form>

        <div className="mt-8 max-w-[68ch]" aria-live="polite">
          {pending && <p className="text-muted">Searching the policy documents…</p>}
          {error && (
            <p role="alert" className="rounded-md border border-danger/40 bg-danger/5 px-4 py-3 text-danger">
              {error}
            </p>
          )}
          {result && !pending && (
            result.declined ? (
              <p className="font-serif text-lg text-muted">{result.answer}</p>
            ) : (
              <AnswerText
                text={result.answer}
                validSources={citations.map((c) => c.n)}
                activeSource={activeSource}
                onCite={setActiveSource}
              />
            )
          )}
          {!result && !pending && !error && (
            <p className="text-muted">
              Answers come only from policy documents your role can see, with each claim linked to
              its clause.
            </p>
          )}
        </div>
      </section>

      {citations.length > 0 && (
        <aside aria-labelledby="sources-heading" className="min-w-0">
          <h2 id="sources-heading" className="mb-3 text-sm font-semibold text-muted">
            Sources
          </h2>
          <SourceList citations={citations} activeSource={activeSource} onSelect={setActiveSource} />
        </aside>
      )}
    </div>
  )
}
