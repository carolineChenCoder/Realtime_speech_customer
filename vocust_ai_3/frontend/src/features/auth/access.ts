import type { AuthUser } from "../../types/auth";

export function hasAnyRole(user: AuthUser | null, roles?: string[]) {
  if (!roles || roles.length === 0) {
    return true;
  }

  if (!user) {
    return false;
  }

  return roles.some((role) => user.roles.includes(role));
}
