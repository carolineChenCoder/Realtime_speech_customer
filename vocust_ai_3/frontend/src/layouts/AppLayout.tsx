import { LogoutOutlined, UserOutlined } from "@ant-design/icons";
import { Avatar, Button, Layout, Menu, Select, Space, Typography } from "antd";
import type { MenuProps } from "antd";
import { Outlet, useLocation, useNavigate } from "react-router-dom";

import { hasAnyRole } from "../features/auth/access";
import { useAuth } from "../features/auth/AuthContext";
import { appRoutes } from "../router/routes";

const { Header, Sider, Content } = Layout;

export function AppLayout() {
  const location = useLocation();
  const navigate = useNavigate();
  const { currentHotel, hotels, setCurrentHotelByCode, signOut, user } = useAuth();
  const visibleRoutes = appRoutes
    .filter((route) => !route.hiddenInMenu && hasAnyRole(user, route.allowedRoles))
    .sort((a, b) => a.navOrder - b.navOrder);

  const groupOrder: Array<{
    key: string;
    label: string;
  }> = [
    { key: "overview", label: "首页" },
    { key: "base_config", label: "基础配置" },
    { key: "validation", label: "运行验证" },
    { key: "quality", label: "质量优化" },
    { key: "data", label: "数据看板" },
  ];

  const routeGroupMap = new Map<string, typeof visibleRoutes>();
  for (const route of visibleRoutes) {
    const existing = routeGroupMap.get(route.navGroup) ?? [];
    existing.push(route);
    routeGroupMap.set(route.navGroup, existing);
  }

  const items: NonNullable<MenuProps["items"]> = [];
  for (const group of groupOrder) {
    const routes = routeGroupMap.get(group.key) ?? [];
    if (!routes.length) {
      continue;
    }

    items.push({
      type: "group",
      key: `group_${group.key}`,
      label: group.label,
      children: routes.sort((a, b) => a.navOrder - b.navOrder).map((route) => ({
        key: route.path,
        icon: route.icon,
        label: route.menuLabel ?? route.label,
        disabled: route.menuDisabled,
      })),
    });
  }

  return (
    <Layout style={{ minHeight: "100vh" }}>
      <Sider width={240} theme="light" style={{ borderRight: "1px solid #eef2f7" }}>
        <div className="brand-block">
          <Typography.Title level={4} style={{ margin: 0 }}>
            Hotel AI Ops
          </Typography.Title>
          <Typography.Text type="secondary">文本链路 MVP</Typography.Text>
        </div>
        <Menu
          mode="inline"
          selectedKeys={[location.pathname]}
          items={items}
          onClick={({ key }) => navigate(key)}
          style={{ borderInlineEnd: "none" }}
        />
      </Sider>
      <Layout>
        <Header className="top-header">
          <Space size="middle" style={{ justifyContent: "space-between", width: "100%" }}>
            <Space size="middle">
              <Typography.Text strong>当前酒店</Typography.Text>
              <Select
                value={currentHotel?.code}
                style={{ width: 220 }}
                options={hotels.map((hotel) => ({
                  value: hotel.code,
                  label: hotel.name,
                }))}
                onChange={setCurrentHotelByCode}
              />
            </Space>
            <Space size="middle">
              <Avatar icon={<UserOutlined />} />
              <div className="user-meta">
                <Typography.Text strong>{user?.display_name}</Typography.Text>
                <Typography.Text type="secondary">{user?.email}</Typography.Text>
              </div>
              <Button icon={<LogoutOutlined />} onClick={signOut}>
                退出
              </Button>
            </Space>
          </Space>
        </Header>
        <Content className="content-shell">
          <Outlet />
        </Content>
      </Layout>
    </Layout>
  );
}
