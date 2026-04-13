import {
  ApartmentOutlined,
  BookOutlined,
  CheckSquareOutlined,
  CompassOutlined,
  ExperimentOutlined,
  FileExcelOutlined,
  GiftOutlined,
  PhoneOutlined,
  DashboardOutlined,
  LineChartOutlined,
  MessageOutlined,
  SettingOutlined,
} from "@ant-design/icons";
import type { ReactNode } from "react";

import { ConversationPage } from "../pages/ConversationPage";
import { DashboardPage } from "../pages/DashboardPage";
import { KnowledgePage } from "../pages/KnowledgePage";
import { OperationsDashboardPage } from "../pages/OperationsDashboardPage";
import { PrelaunchValidationPage } from "../pages/PrelaunchValidationPage";
import { QuickStartPage } from "../pages/QuickStartPage";
import { QualityPage } from "../pages/QualityPage";
import { CollectionFormConfigPage } from "../pages/CollectionFormConfigPage";
import { ServiceConfigPage } from "../pages/ServiceConfigPage";
import { TestWindowPage } from "../pages/TestWindowPage";

export type AppNavGroup =
  | "overview"
  | "base_config"
  | "validation"
  | "quality"
  | "data";

export interface AppRouteConfig {
  path: string;
  label: string;
  icon: ReactNode;
  element: ReactNode;
  navGroup: AppNavGroup;
  navOrder: number;
  allowedRoles?: string[];
  hiddenInMenu?: boolean;
  menuDisabled?: boolean;
  menuLabel?: ReactNode;
}

export const appRoutes: AppRouteConfig[] = [
  {
    path: "/quick-start",
    label: "快速上手指导",
    icon: <CompassOutlined />,
    element: <QuickStartPage />,
    navGroup: "overview",
    navOrder: 10,
    allowedRoles: ["super_admin", "hotel_admin", "knowledge_operator", "quality_operator", "readonly"],
  },
  {
    path: "/dashboard",
    label: "项目概览",
    icon: <DashboardOutlined />,
    element: <DashboardPage />,
    navGroup: "overview",
    navOrder: 20,
    allowedRoles: ["super_admin", "hotel_admin", "knowledge_operator", "quality_operator", "readonly"],
  },
  {
    path: "/collection-form-config",
    label: "一键信息采集表",
    icon: <FileExcelOutlined />,
    element: <CollectionFormConfigPage />,
    navGroup: "base_config",
    navOrder: 5,
    allowedRoles: ["super_admin", "hotel_admin", "knowledge_operator"],
  },
  {
    path: "/consultation-config",
    label: "咨询配置",
    icon: <BookOutlined />,
    element: <KnowledgePage mode="consultation" />,
    navGroup: "base_config",
    navOrder: 10,
    allowedRoles: ["super_admin", "hotel_admin", "knowledge_operator"],
  },
  {
    path: "/transfer-config",
    label: "转接配置",
    icon: <PhoneOutlined />,
    element: <KnowledgePage mode="transfer" />,
    navGroup: "base_config",
    navOrder: 20,
    allowedRoles: ["super_admin", "hotel_admin", "knowledge_operator"],
  },
  {
    path: "/knowledge",
    label: "知识管理（旧）",
    icon: <BookOutlined />,
    element: <KnowledgePage mode="consultation" />,
    navGroup: "base_config",
    navOrder: 99,
    allowedRoles: ["super_admin", "hotel_admin", "knowledge_operator"],
    hiddenInMenu: true,
  },
  {
    path: "/test-window",
    label: "文本测试",
    icon: <MessageOutlined />,
    element: <TestWindowPage />,
    navGroup: "validation",
    navOrder: 10,
    allowedRoles: ["super_admin", "hotel_admin", "knowledge_operator", "quality_operator"],
  },
  {
    path: "/service-config",
    label: "服务配置",
    icon: <SettingOutlined />,
    element: <ServiceConfigPage pageType="service" />,
    navGroup: "base_config",
    navOrder: 30,
    allowedRoles: ["super_admin", "hotel_admin"],
  },
  {
    path: "/item-catalog",
    label: "物品清单配置",
    icon: <GiftOutlined />,
    element: <ServiceConfigPage pageType="item_catalog" />,
    navGroup: "base_config",
    navOrder: 40,
    allowedRoles: ["super_admin", "hotel_admin"],
  },
  {
    path: "/conversations",
    label: "会话中心",
    icon: <ApartmentOutlined />,
    element: <ConversationPage />,
    navGroup: "validation",
    navOrder: 20,
    allowedRoles: ["super_admin", "hotel_admin", "knowledge_operator", "quality_operator", "readonly"],
  },
  {
    path: "/prelaunch-validation",
    label: "上线前验证（黄金集）",
    icon: <ExperimentOutlined />,
    element: <PrelaunchValidationPage />,
    navGroup: "validation",
    navOrder: 30,
    allowedRoles: ["super_admin", "hotel_admin", "knowledge_operator", "quality_operator"],
  },
  {
    path: "/quality",
    label: "质检中心",
    icon: <CheckSquareOutlined />,
    element: <QualityPage />,
    navGroup: "quality",
    navOrder: 10,
    allowedRoles: ["super_admin", "hotel_admin", "quality_operator"],
  },
  {
    path: "/operations-dashboard",
    label: "运营数据看板",
    menuLabel: "运营数据看板（建设中）",
    icon: <LineChartOutlined />,
    element: <OperationsDashboardPage />,
    navGroup: "data",
    navOrder: 10,
    allowedRoles: ["super_admin", "hotel_admin", "quality_operator", "knowledge_operator", "readonly"],
    menuDisabled: true,
  },
];
