import { screen } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { http, HttpResponse } from 'msw'
import { describe, expect, it } from 'vitest'
import { AppRoutes } from '../App'
import { getSession } from '../auth/session'
import { renderWithSession } from '../test/renderWithSession'
import { server } from '../test/setup'

describe('LoginPage', () => {
  it('offers one button per demo role and says it is a demo login', () => {
    renderWithSession(<AppRoutes />, { role: null, route: '/login' })

    for (const name of ['Employee', 'Support agent', 'Finance manager', 'Admin']) {
      expect(screen.getByRole('button', { name })).toBeInTheDocument()
    }
    expect(screen.getByText(/demo/i)).toBeInTheDocument()
  })

  it('login stores session and goes to ask', async () => {
    renderWithSession(<AppRoutes />, { role: null, route: '/login' })

    await userEvent.setup().click(screen.getByRole('button', { name: 'Finance manager' }))

    expect(await screen.findByText('Searching as Finance manager')).toBeInTheDocument()
    expect(screen.getByRole('textbox', { name: /ask about refund policy/i })).toBeInTheDocument()
    expect(getSession()?.user.role).toBe('finance_manager')
  })

  it('login failure is announced', async () => {
    server.use(
      http.post('*/api/auth/login', () =>
        HttpResponse.json({ detail: 'Unknown user' }, { status: 401 }),
      ),
    )
    renderWithSession(<AppRoutes />, { role: null, route: '/login' })

    await userEvent.setup().click(screen.getByRole('button', { name: 'Admin' }))

    expect(await screen.findByRole('alert')).toBeInTheDocument()
    expect(getSession()).toBeNull()
  })
})
