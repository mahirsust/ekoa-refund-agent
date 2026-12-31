import { screen, within } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { http, HttpResponse } from 'msw'
import { describe, expect, it } from 'vitest'
import { declinedAnswer } from '../test/handlers'
import { renderWithSession } from '../test/renderWithSession'
import { server } from '../test/setup'
import { AskPage } from './AskPage'

async function ask(question: string) {
  const user = userEvent.setup()
  await user.type(screen.getByRole('textbox', { name: /ask about refund policy/i }), question)
  await user.click(screen.getByRole('button', { name: 'Ask' }))
  return user
}

describe('AskPage', () => {
  it('shows answer and sources', async () => {
    renderWithSession(<AskPage />)

    await ask('Do I need a photo?')

    expect(await screen.findByText(/need a photo taken within 7 days/)).toBeInTheDocument()
    const sources = screen.getByRole('list', { name: 'Sources' })
    expect(within(sources).getByText('§3.4')).toBeInTheDocument()
    expect(within(sources).getByText('§2.1')).toBeInTheDocument()
    expect(within(sources).getByText('Refund Policy v3 · p. 1')).toBeInTheDocument()
    expect(within(sources).getByText('Refund Policy v3 · pp. 1–2')).toBeInTheDocument()
  })

  it('sends the question with the session token', async () => {
    let seen: { auth: string | null; body: unknown } | null = null
    server.use(
      http.post('*/api/chat', async ({ request }) => {
        seen = { auth: request.headers.get('Authorization'), body: await request.json() }
        return HttpResponse.json(declinedAnswer)
      }),
    )
    renderWithSession(<AskPage />, { role: 'finance_manager' })

    await ask('Reserve size?')

    await screen.findByText(declinedAnswer.answer)
    expect(seen).toEqual({ auth: 'Bearer token-finance_manager', body: { question: 'Reserve size?' } })
  })

  it('clicking a citation highlights its source', async () => {
    renderWithSession(<AskPage />)
    const user = await ask('Do I need a photo?')

    await user.click(await screen.findByRole('button', { name: 'Source 1' }))

    const items = within(screen.getByRole('list', { name: 'Sources' })).getAllByRole('listitem')
    expect(items[0]).toHaveAttribute('aria-current', 'true')
    expect(items[1]).not.toHaveAttribute('aria-current')
  })

  it('declined answer shows no sources', async () => {
    server.use(http.post('*/api/chat', () => HttpResponse.json(declinedAnswer)))
    renderWithSession(<AskPage />)

    await ask('Crypto refunds?')

    expect(await screen.findByText(declinedAnswer.answer)).toBeInTheDocument()
    expect(screen.queryByRole('list', { name: 'Sources' })).not.toBeInTheDocument()
    expect(screen.queryByRole('button', { name: /Source \d/ })).not.toBeInTheDocument()
  })

  it('error is announced', async () => {
    server.use(
      http.post('*/api/chat', () =>
        HttpResponse.json({ detail: 'ollama is unavailable' }, { status: 503 }),
      ),
    )
    renderWithSession(<AskPage />)

    await ask('Do I need a photo?')

    expect(await screen.findByRole('alert')).toHaveTextContent('ollama is unavailable')
  })

  it('ask disabled while empty', async () => {
    renderWithSession(<AskPage />)
    const user = userEvent.setup()
    const button = screen.getByRole('button', { name: 'Ask' })

    expect(button).toBeDisabled()
    await user.type(screen.getByRole('textbox', { name: /ask about refund policy/i }), '   ')
    expect(button).toBeDisabled()
  })
})
