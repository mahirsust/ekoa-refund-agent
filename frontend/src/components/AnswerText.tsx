import { Fragment } from 'react'

const MARKER = /\[(\d+(?:\s*,\s*\d+)*)\]/g

interface Props {
  text: string
  validSources: number[]
  activeSource: number | null
  onCite: (n: number) => void
}

/** Answer prose with each [n] marker rendered as a button that selects source n. */
export function AnswerText({ text, validSources, activeSource, onCite }: Props) {
  const parts: React.ReactNode[] = []
  let last = 0
  for (const match of text.matchAll(MARKER)) {
    parts.push(text.slice(last, match.index))
    const numbers = match[1]
      .split(',')
      .map((s) => Number(s.trim()))
      .filter((n) => validSources.includes(n))
    parts.push(
      <span key={match.index} className="whitespace-nowrap">
        {numbers.map((n) => (
          <button
            key={n}
            type="button"
            aria-label={`Source ${n}`}
            aria-pressed={activeSource === n}
            onClick={() => onCite(n)}
            className="mx-px rounded-sm px-1 align-super font-sans text-[0.7em] font-semibold text-accent underline-offset-2 hover:underline focus-visible:outline-2 focus-visible:outline-offset-1 focus-visible:outline-accent aria-pressed:bg-accent aria-pressed:text-white"
          >
            {n}
          </button>
        ))}
      </span>,
    )
    last = match.index + match[0].length
  }
  parts.push(text.slice(last))

  return (
    <p className="font-serif text-lg leading-relaxed text-ink">
      {parts.map((part, i) => (
        <Fragment key={i}>{part}</Fragment>
      ))}
    </p>
  )
}
