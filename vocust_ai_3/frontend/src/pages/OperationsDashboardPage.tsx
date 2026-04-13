import { Card, Typography } from "antd";

export function OperationsDashboardPage() {
  return (
    <div>
      <Typography.Title level={2}>运营数据看板</Typography.Title>
      <Typography.Paragraph type="secondary">
        当前模块正在建设中，后续将提供咨询命中率、转接率、服务完成率、质检趋势等运营指标。
      </Typography.Paragraph>
      <Card>
        <Typography.Text type="secondary">建设中...</Typography.Text>
      </Card>
    </div>
  );
}
