import { LockOutlined, MailOutlined } from "@ant-design/icons";
import { Alert, Button, Card, Form, Input, Space, Typography } from "antd";
import { useEffect, useState } from "react";
import { useLocation, useNavigate } from "react-router-dom";

import { useAuth } from "../features/auth/AuthContext";

interface LoginFormValues {
  email: string;
  password: string;
}

export function LoginPage() {
  const navigate = useNavigate();
  const location = useLocation();
  const { isAuthenticated, signIn } = useAuth();
  const [errorMessage, setErrorMessage] = useState<string | null>(null);
  const [isSubmitting, setIsSubmitting] = useState(false);

  useEffect(() => {
    if (!isAuthenticated) {
      return;
    }

    const nextPath = (location.state as { from?: { pathname?: string } } | null)?.from?.pathname;
    navigate(nextPath ?? "/quick-start", { replace: true });
  }, [isAuthenticated, location.state, navigate]);

  const handleFinish = async (values: LoginFormValues) => {
    setErrorMessage(null);
    setIsSubmitting(true);

    try {
      await signIn(values);
      const nextPath = (location.state as { from?: { pathname?: string } } | null)?.from?.pathname;
      navigate(nextPath ?? "/quick-start", { replace: true });
    } catch {
      setErrorMessage("登录失败，请检查账号密码或后端服务状态。");
    } finally {
      setIsSubmitting(false);
    }
  };

  return (
    <div className="login-shell">
      <Card className="login-card" bordered={false}>
        <Space direction="vertical" size="large" style={{ width: "100%" }}>
          <div>
            <Typography.Title level={2} style={{ marginBottom: 8 }}>
              Hotel AI Ops
            </Typography.Title>
            <Typography.Paragraph type="secondary" style={{ marginBottom: 0 }}>
              酒店 AI 客服后台管理系统
            </Typography.Paragraph>
          </div>

          {errorMessage ? <Alert type="error" message={errorMessage} showIcon /> : null}

          <Form<LoginFormValues>
            layout="vertical"
            initialValues={{ email: "demo@vocust.ai", password: "Demo@123456" }}
            onFinish={handleFinish}
          >
            <Form.Item
              label="邮箱"
              name="email"
              rules={[{ required: true, message: "请输入邮箱" }]}
            >
              <Input prefix={<MailOutlined />} placeholder="请输入邮箱" />
            </Form.Item>
            <Form.Item
              label="密码"
              name="password"
              rules={[{ required: true, message: "请输入密码" }]}
            >
              <Input.Password prefix={<LockOutlined />} placeholder="请输入密码" />
            </Form.Item>

            <Button type="primary" htmlType="submit" block loading={isSubmitting}>
              登录系统
            </Button>
          </Form>

          <Alert
            type="info"
            showIcon
            message="演示账号已预填"
            description="当前阶段使用开发态登录骨架，后续会替换为数据库用户与权限体系。"
          />
        </Space>
      </Card>
    </div>
  );
}
