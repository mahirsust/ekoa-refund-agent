import { useCallback } from 'react'
import { useNavigate } from 'react-router'
import { UnauthorizedError } from '../api/client'

/** Returns a handler that sends the user to /login when an API call says the session ended.
 * It returns true when it handled the error. */
export function useUnauthorizedRedirect(): (error: unknown) => boolean {
  const navigate = useNavigate()
  return useCallback(
    (error: unknown) => {
      if (!(error instanceof UnauthorizedError)) return false
      navigate('/login', { replace: true })
      return true
    },
    [navigate],
  )
}
