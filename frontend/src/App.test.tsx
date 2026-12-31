import { screen } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { http, HttpResponse } from 'msw'
import { describe, expect, it } from 'vitest'
import { AppRoutes } from './App'
import { getSession } from './auth/session'
import { renderWithSession } from './test/renderWithSession'
import { server } from './test/setup'

describe('App routing', () => {
  it('unauthenticated visit redirects to login', () => {
    renderWithSession(<AppRoutes />, { role: null, route: '/ask' })

    expect(screen.getByRole('button', { name: 'Employee' })).toBeInTheDocument()
    expect(screen.queryByRole('textbox', { name: /ask about refund policy/i })).toBeNull()
  })

  it('root goes to ask', () => {
    renderWithSession(<AppRoutes />, { route: '/' })

    expect(screen.getByRole('textbox', { name: /ask about refund policy/i })).toBeInTheDocument()
  })

  it('documents link only for admin', () => {
    const { unmount } = renderWithSession(<AppRoutes />, { role: 'employee', route: '/ask' })
    expect(screen.getByText('Searching as Employee')).toBeInTheDocument()
    expect(screen.queryByRole('link', { name: 'Documents' })).toBeNull()
    unmount()
    sessionStorage.clear()

    renderWithSession(<AppRoutes />, { role: 'admin', route: '/ask' })
    expect(screen.getByRole('link', { name: 'Documents' })).toBeInTheDocument()
  })

  it('non-admin cannot open documents', () => {
    renderWithSession(<AppRoutes />, { role: 'employee', route: '/documents' })

    expect(screen.getByRole('textbox', { name: /ask about refund policy/i })).toBeInTheDocument()
    expect(screen.queryByRole('heading', { name: 'Documents' })).toBeNull()
  })

  it('evaluation link only for admin', () => {
    const { unmount } = renderWithSession(<AppRoutes />, { role: 'finance_manager', route: '/ask' })
    expect(screen.queryByRole('link', { name: 'Evaluation' })).toBeNull()
    unmount()
    sessionStorage.clear()

    renderWithSession(<AppRoutes />, { role: 'admin', route: '/ask' })
    expect(screen.getByRole('link', { name: 'Evaluation' })).toBeInTheDocument()
  })

  it('non-admin cannot open evaluation', () => {
    renderWithSession(<AppRoutes />, { role: 'employee', route: '/evaluation' })

    expect(screen.getByRole('textbox', { name: /ask about refund policy/i })).toBeInTheDocument()
    expect(screen.queryByRole('heading', { name: 'Evaluation' })).toBeNull()
  })

  it('log out clears the session', async () => {
    renderWithSession(<AppRoutes />, { role: 'support_agent', route: '/ask' })

    await userEvent.setup().click(screen.getByRole('button', { name: 'Log out' }))

    expect(screen.getByRole('button', { name: 'Employee' })).toBeInTheDocument()
    expect(getSession()).toBeNull()
  })

  it('401 logs out', async () => {
    server.use(
      http.post('*/api/chat', () =>
        HttpResponse.json({ detail: 'Not authenticated' }, { status: 401 }),
      ),
    )
    renderWithSession(<AppRoutes />, { role: 'employee', route: '/ask' })
    const user = userEvent.setup()

    await user.type(screen.getByRole('textbox', { name: /ask about refund policy/i }), 'Photo?')
    await user.click(screen.getByRole('button', { name: 'Ask' }))

    expect(await screen.findByRole('button', { name: 'Employee' })).toBeInTheDocument()
    expect(getSession()).toBeNull()
  })
})
