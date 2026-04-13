import { ApartmentOutlined, DeploymentUnitOutlined, PhoneOutlined } from "@ant-design/icons";
import { Button, Card, Col, Modal, Row, Space, Steps, Tabs, Tag, Typography } from "antd";
import { useState } from "react";
import { useNavigate } from "react-router-dom";

import { MermaidDiagram } from "../components/MermaidDiagram";

const PRODUCT_SIMPLIFIED_FLOW_CHART = String.raw`
flowchart TD
    A[用户Query] --> B{识别业务类型}
    B -->|咨询类| C[咨询处理]
    B -->|服务类| D[服务处理]
    B -->|转接类| E[转接处理]
    B -->|闲聊类| F[闲聊处理]
    B -->|兜底类| G[兜底处理]

    C --> C1{命中问答?}
    C1 -->|是| C2[播报答案]
    C1 -->|否| C3[RAG检索+生成答案]
    C3 --> C4{是否可靠?}
    C4 -->|是| C2
    C4 -->|否| G

    D --> D1[识别服务意图]
    D1 --> D2[收集必填/选填槽位]
    D2 --> D3[确认服务内容]
    D3 --> D4[执行动作: 播报/播报转人工/挂断]
    D4 --> D5[完成话术: 含槽位总括]

    E --> E1[命中转接意图或规则]
    E1 --> E2[播报并转人工]

    F --> F1[大模型闲聊回复]

    G --> G1[无法可靠处理]
    G1 --> G2[播报转人工建议]

    C2 --> Z[结束]
    D5 --> Z
    E2 --> Z
    F1 --> Z
    G2 --> Z
`;

const SYSTEM_RUNTIME_FLOW_CHART = String.raw`
flowchart TD
    A[用户Query] --> B{Pending Action待办动作?}
    B -->|是| B1[待办动作确认/执行转接]
    B -->|否| C{用户主动转人工规则命中?}
    C -->|是| C1[转接类: 规则直出转接话术]
    C -->|否| D{闲聊规则命中?}
    D -->|是| D1[闲聊类: DeepSeek闲聊回复]
    D -->|否| E[构造咨询查询候选/上下文意图分析]

    E --> F[并行打分: 咨询QA/转接QA/草稿/服务意图]
    F --> G{服务分 >= 知识分?}
    G -->|是| S[进入服务FSM]
    G -->|否| H{低置信且可尝试LLM服务路由?}
    H -->|是| H1[LLM路由到服务意图并预填槽位]
    H1 --> S
    H -->|否| I{转接QA优先?}
    I -->|是| I1[转接类QA回复<br/>支持轮次触发转人工]
    I -->|否| J{咨询QA命中?}
    J -->|是| J1[咨询类QA回复<br/>支持轮次触发转人工]
    J -->|否| K{草稿命中?}
    K -->|是| K1[咨询类草稿回复]
    K -->|否| L[RAG检索+生成]
    L --> L1{焦点一致性/存在性守卫通过?}
    L1 -->|是| L2[RAG回答]
    L1 -->|否| M[兜底类: 未命中/不可靠 -> 转人工导向话术]

    B1 --> Z[结束]
    C1 --> Z
    D1 --> Z
    I1 --> Z
    J1 --> Z
    K1 --> Z
    L2 --> Z
    M --> Z
    S --> Z
`;

const SERVICE_FSM_FLOW_CHART = String.raw`
flowchart TD
    A[进入_handle_service_turn] --> B{MoreHelp后续分支?}
    B -->|是| B1[继续/结束/澄清]
    B -->|否| C{新意图且命中执行时间窗=转人工?}
    C -->|是| C1[服务类直接播报并转接]
    C -->|否| D[规则提槽]

    D --> D1{规则校验失败或引导话术/选项话术?}
    D1 -->|是| D2[返回追问/澄清]
    D1 -->|否| E[计算必填缺失槽位]

    E --> F{需要LLM提槽兜底?}
    F -->|是| F1[LLM提槽并合并]
    F -->|否| G[跳过LLM]
    F1 --> G

    G --> H{item_name仍缺失?}
    H -->|是| H1[候选生成: LLM候选优先, 用户原话反查兜底]
    H1 --> H2{候选数}
    H2 -->|1个| H3[自动填充该物品]
    H2 -->|多个| H4[直接问: 我们有A/B, 您要哪一种?]
    H2 -->|0个| I
    H3 --> I

    I{还有必填缺失?}
    I -->|是| I1[按slot模板追问/澄清]
    I -->|否| J{可选槽位追问条件满足?}
    J -->|是| J1[追问可选槽位-可跳过]
    J -->|否| K[进入确认态: 播报确认模板+槽位摘要]

    K --> L{用户确认?}
    L -->|取消| L1[取消话术]
    L -->|模糊| L2[确认澄清]
    L -->|是| M[生成完成话术+槽位总括+更多帮助]

    M --> N{有排队服务意图?}
    N -->|是| N1[切换到下一个服务意图继续FSM]
    N -->|否| O[完成]
    B1 --> O
    C1 --> O
    L1 --> O
`;

const PHONE_RUNTIME_FLOW_CHART = String.raw`
flowchart LR
    A[来电接入 SBC/CTI] --> B[会话初始化]
    B --> B1[注入 caller_id / hotel_code / room_number_from_cti]
    B1 --> C[ASR流式转写]
    C --> D[对话引擎 API]
    D --> E{命中类型}
    E -->|咨询| F[QA/RAG链路]
    E -->|服务| G[意图+提槽+FSM]
    E -->|兜底| H[人工协助策略]

    G --> G1{用户口述房号?}
    G1 -->|否| G2[默认使用CTI透传房号]
    G1 -->|是| G3{口述房号=CTI房号?}
    G3 -->|是| G2
    G3 -->|否| G4[触发二次确认<br/>是否为其他房间下单]
    G4 --> G5[记录 target_room_number 与 source_room_number]

    F --> I[TTS播报]
    G2 --> I
    G5 --> I
    H --> J[转人工队列]

    J --> J1[SLA计时/排队位置/超时降级策略]
    J1 --> I

    I --> K[用户继续说话]
    K --> C
`;

export function QuickStartPage() {
  const navigate = useNavigate();
  const [isFlowModalOpen, setIsFlowModalOpen] = useState(false);

  return (
    <div>
      <Space align="start" style={{ justifyContent: "space-between", width: "100%" }}>
        <Typography.Title level={2} style={{ marginBottom: 0 }}>
          快速上手指导
        </Typography.Title>
        <Button
          type="default"
          icon={<DeploymentUnitOutlined />}
          onClick={() => setIsFlowModalOpen(true)}
        >
          系统流程
        </Button>
      </Space>
      <Typography.Paragraph type="secondary">
        按“先配置、再验证、再优化”的顺序，10 分钟内完成机器人首轮可用配置。
      </Typography.Paragraph>

      <Card>
        <Steps
          direction="vertical"
          size="small"
          items={[
            {
              title: "先做基础配置",
              description: "先用一键信息采集表完成首轮导入，再补充咨询问答、转接规则和服务槽位。",
            },
            {
              title: "进行文本验证",
              description: "在文本测试中跑典型问题，确保问答、转接、服务提槽符合预期。",
            },
            {
              title: "查看会话并做质检优化",
              description: "从会话中心与质检中心定位问题并持续迭代。",
            },
          ]}
        />
      </Card>

      <Row gutter={[16, 16]} style={{ marginTop: 16 }}>
        <Col xs={24} md={12} xl={8}>
          <Card
            title={
              <Space>
                <span>一键信息采集表</span>
                <Tag color="blue">基础配置</Tag>
              </Space>
            }
            extra={
              <Button type="link" onClick={() => navigate("/collection-form-config")}>
                进入
              </Button>
            }
          >
            <Typography.Text type="secondary">
              下载模板并批量导入咨询、转接、服务和词典配置，快速完成首轮初始化。
            </Typography.Text>
          </Card>
        </Col>
        <Col xs={24} md={12} xl={8}>
          <Card
            title={
              <Space>
                <span>咨询配置</span>
                <Tag color="blue">基础配置</Tag>
              </Space>
            }
            extra={
              <Button type="link" onClick={() => navigate("/consultation-config")}>
                进入
              </Button>
            }
          >
            <Typography.Text type="secondary">
              维护常见咨询问答、有效期和播报策略。
            </Typography.Text>
          </Card>
        </Col>
        <Col xs={24} md={12} xl={8}>
          <Card
            title={
              <Space>
                <span>转接配置</span>
                <Tag color="blue">基础配置</Tag>
              </Space>
            }
            extra={
              <Button type="link" onClick={() => navigate("/transfer-config")}>
                进入
              </Button>
            }
          >
            <Typography.Text type="secondary">
              维护转人工、N 次触发、号码与工单策略。
            </Typography.Text>
          </Card>
        </Col>
        <Col xs={24} md={12} xl={8}>
          <Card
            title={
              <Space>
                <span>服务配置</span>
                <Tag color="blue">基础配置</Tag>
              </Space>
            }
            extra={
              <Button type="link" onClick={() => navigate("/service-config")}>
                进入
              </Button>
            }
          >
            <Typography.Text type="secondary">
              配置服务意图、槽位模板、绑定关系与行业模板。
            </Typography.Text>
          </Card>
        </Col>
        <Col xs={24} md={12} xl={8}>
          <Card
            title={
              <Space>
                <span>文本测试</span>
                <Tag color="green">运行验证</Tag>
              </Space>
            }
            extra={
              <Button type="link" onClick={() => navigate("/test-window")}>
                进入
              </Button>
            }
          >
            <Typography.Text type="secondary">
              逐条测试用户问题，查看命中来源和回复效果。
            </Typography.Text>
          </Card>
        </Col>
        <Col xs={24} md={12} xl={8}>
          <Card
            title={
              <Space>
                <span>会话中心</span>
                <Tag color="green">运行验证</Tag>
              </Space>
            }
            extra={
              <Button type="link" onClick={() => navigate("/conversations")}>
                进入
              </Button>
            }
          >
            <Typography.Text type="secondary">
              复盘真实会话，定位转接、提槽和答复问题。
            </Typography.Text>
          </Card>
        </Col>
        <Col xs={24} md={12} xl={8}>
          <Card
            title={
              <Space>
                <span>质检中心</span>
                <Tag color="purple">质量优化</Tag>
              </Space>
            }
            extra={
              <Button type="link" onClick={() => navigate("/quality")}>
                进入
              </Button>
            }
          >
            <Typography.Text type="secondary">
              发起质检任务，汇总问题并生成优化建议。
            </Typography.Text>
          </Card>
        </Col>
      </Row>

      <Modal
        title="系统流程"
        open={isFlowModalOpen}
        onCancel={() => setIsFlowModalOpen(false)}
        footer={null}
        width="92vw"
        styles={{ body: { paddingTop: 12 } }}
      >
        <Tabs
          defaultActiveKey="product"
          items={[
            {
              key: "product",
              label: (
                <Space size={6}>
                  <ApartmentOutlined />
                  <span>产品版简化图</span>
                </Space>
              ),
              children: (
                <MermaidDiagram chart={PRODUCT_SIMPLIFIED_FLOW_CHART} />
              ),
            },
            {
              key: "runtime",
              label: (
                <Space size={6}>
                  <ApartmentOutlined />
                  <span>现网主流程（技术版）</span>
                </Space>
              ),
              children: (
                <MermaidDiagram chart={SYSTEM_RUNTIME_FLOW_CHART} />
              ),
            },
            {
              key: "service",
              label: (
                <Space size={6}>
                  <DeploymentUnitOutlined />
                  <span>服务FSM（技术版）</span>
                </Space>
              ),
              children: (
                <MermaidDiagram chart={SERVICE_FSM_FLOW_CHART} />
              ),
            },
            {
              key: "phone",
              label: (
                <Space size={6}>
                  <PhoneOutlined />
                  <span>电话接入链路（预留）</span>
                </Space>
              ),
              children: (
                <MermaidDiagram chart={PHONE_RUNTIME_FLOW_CHART} />
              ),
            },
          ]}
        />
      </Modal>
    </div>
  );
}
