import { Result } from "antd";
import { Outlet } from "react-router-dom";

import { hasAnyRole } from "./access";
import { useAuth } from "./AuthContext";

interface RequireRoleProps {
  allowedRoles?: string[];
}

export function RequireRole({ allowedRoles }: RequireRoleProps) {
  const { user } = useAuth();

  if (!hasAnyRole(user, allowedRoles)) {
    return <Result status="403" title="403" subTitle="当前账号暂无此页面访问权限。" />;
  }

  return <Outlet />;
}
