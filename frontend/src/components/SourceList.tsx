import { useEffect, useRef } from 'react'
import type { Citation } from '../api/types'

interface Props {
  citations: Citation[]
  activeSource: number | null
  onSelect: (n: number) => void
}

function pageLabel(c: Citation): string {
  return c.page_start === c.page_end ? `p. ${c.page_start}` : `pp. ${c.page_start}–${c.page_end}`
}

export function SourceList({ citations, activeSource, onSelect }: Props) {
  const activeRef = useRef<HTMLLIElement>(null)

  useEffect(() => {
    // jsdom has no scrollIntoView
    activeRef.current?.scrollIntoView?.({ block: 'nearest', behavior: 'smooth' })
  }, [activeSource])

  return (
    <ol aria-label="Sources" className="space-y-3">
      {citations.map((c) => {
        const active = c.n === activeSource
        return (
          <li
            key={c.n}
            ref={active ? activeRef : undefined}
            aria-current={active ? 'true' : undefined}
            className="rounded-md border border-rule bg-panel p-4 motion-safe:transition-colors aria-[current=true]:border-highlight-edge aria-[current=true]:bg-highlight"
          >
            <button
              type="button"
              onClick={() => onSelect(c.n)}
              className="flex w-full items-baseline gap-3 text-left focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-accent"
            >
              <span className="text-sm font-semibold text-accent">{c.n}</span>
              <span className="font-serif text-xl font-semibold text-ink">{c.clause_id}</span>
              <span className="text-sm text-muted">
                {c.section_path.at(-1)?.replace(c.clause_id, '').trim()}
              </span>
            </button>
            <p className="mt-1 pl-6 text-xs text-muted">
              {`${c.doc_title} ${c.version} · ${pageLabel(c)}`}
            </p>
            <blockquote className="mt-2 pl-6 font-serif text-[0.95rem] leading-relaxed text-ink">
              {c.text}
            </blockquote>
          </li>
        )
      })}
    </ol>
  )
}
