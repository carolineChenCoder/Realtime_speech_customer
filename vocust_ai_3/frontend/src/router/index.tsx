import { Navigate, Route, Routes } from "react-router-dom";

import { RequireAuth } from "../features/auth/RequireAuth";
import { RequireRole } from "../features/auth/RequireRole";
import { AppLayout } from "../layouts/AppLayout";
import { LoginPage } from "../pages/LoginPage";
import { appRoutes } from "./routes";

export function AppRouter() {
  return (
    <Routes>
      <Route path="/login" element={<LoginPage />} />
      <Route element={<RequireAuth />}>
        <Route element={<AppLayout />}>
          <Route path="/" element={<Navigate to="/quick-start" replace />} />
          {appRoutes.map((route) => (
            <Route key={route.path} element={<RequireRole allowedRoles={route.allowedRoles} />}>
              <Route path={route.path} element={route.element} />
            </Route>
          ))}
        </Route>
      </Route>
    </Routes>
  );
}
