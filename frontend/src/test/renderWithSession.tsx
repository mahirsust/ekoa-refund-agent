import { render } from '@testing-library/react'
import type { ReactElement } from 'react'
import { MemoryRouter } from 'react-router'
import type { Role, User } from '../api/types'
import { setSession } from '../auth/session'

const DISPLAY: Record<Role, string> = {
  employee: 'Employee',
  support_agent: 'Support agent',
  finance_manager: 'Finance manager',
  admin: 'Admin',
}

export function demoUser(role: Role): User {
  return { username: role, display_name: DISPLAY[role], role }
}

export function renderWithSession(
  ui: ReactElement,
  { role = 'employee', route = '/' }: { role?: Role | null; route?: string } = {},
) {
  if (role) setSession({ token: `token-${role}`, user: demoUser(role) })
  return render(<MemoryRouter initialEntries={[route]}>{ui}</MemoryRouter>)
}
