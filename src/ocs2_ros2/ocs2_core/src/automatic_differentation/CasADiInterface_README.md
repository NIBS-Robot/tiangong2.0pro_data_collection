# CasADiInterface - CppAdInterface的CasADi替代实现

## 概述

`CasADiInterface` 是使用CasADi库实现的自动微分接口，旨在替代OCS2中的`CppAdInterface`。它提供了相同的API接口，但具有更强大的符号计算能力和更好的数值稳定性。

## 主要特性

### ✅ **完全兼容的API**
- 与`CppAdInterface`相同的函数接口
- 支持参数化函数 `y = f(x, p)` 和简单函数 `y = f(x)`
- 相同的构造函数参数和方法签名

### 🚀 **增强功能**
- **符号计算**：基于CasADi的强大符号处理能力
- **稀疏矩阵支持**：自动处理稀疏雅可比和海塞矩阵
- **代码生成**：支持生成高效的C代码
- **多种求解器集成**：更好的与优化求解器集成

### 🎯 **核心功能**
- 函数值计算：`getFunctionValue()`
- 雅可比矩阵：`getJacobian()`
- 海塞矩阵：`getHessian()`
- Gauss-Newton近似：`getGaussNewtonApproximation()`
- 模型保存/加载：`createModels()`, `loadModels()`

## 文件结构

```
src/ocs2_ros2/ocs2_core/
├── include/ocs2_core/automatic_differentiation/
│   └── CasADiInterface.h                    # 头文件
└── src/automatic_differentation/
    ├── CasADiInterface.cpp                  # 实现文件
    ├── CasADiInterface_example.cpp          # 使用示例
    ├── testCasADiInterface.cpp              # 测试程序
    └── CasADiInterface_README.md            # 本文档
```

## 使用方法

### 1. 基本使用

```cpp
#include <ocs2_core/automatic_differentiation/CasADiInterface.h>

// 定义函数
casadi::MX myFunction(const casadi::MX& x) {
    return x(0)*x(0) + x(1)*x(1);  // f(x) = x₀² + x₁²
}

// 创建接口
CasADiInterface interface(myFunction, 2, "my_model");

// 生成模型
interface.createModels(CasADiInterface::ApproximationOrder::Second);

// 计算函数值和导数
vector_t x(2); x << 1.0, 2.0;
vector_t f_val = interface.getFunctionValue(x);
matrix_t jac = interface.getJacobian(x);
matrix_t hess = interface.getHessian(0, x);
```

### 2. 参数化函数

```cpp
// 参数化函数 f(x,p) = ||x - p||²
casadi::MX distanceFunction(const casadi::MX& x, const casadi::MX& p) {
    casadi::MX diff = x - p;
    return casadi::MX::mtimes(diff.T(), diff);
}

// 创建接口（变量维度=3, 参数维度=3）
CasADiInterface interface(distanceFunction, 3, 3, "distance_model");
interface.createModels();

// 使用
vector_t x(3), p(3);
x << 1, 2, 3;
p << 0, 1, 2;
vector_t result = interface.getFunctionValue(x, p);
```

### 3. 替换现有CppAdInterface代码

只需要将头文件包含和类名替换：

```cpp
// 原来的代码
#include <ocs2_core/automatic_differentiation/CppAdInterface.h>
CppAdInterface interface(adFunction, varDim, paramDim, modelName);

// 替换后的代码
#include <ocs2_core/automatic_differentiation/CasADiInterface.h>
CasADiInterface interface(casadiFunction, varDim, paramDim, modelName);
```

## API参考

### 构造函数

```cpp
// 参数化函数构造器
CasADiInterface(casadi_function_t casadiFunction, 
                size_t variableDim, size_t parameterDim,
                std::string modelName, 
                std::string folderName = "/tmp/ocs2",
                std::vector<std::string> compileFlags = {"-O3", "-g", "-march=native", "-mtune=native", "-ffast-math"});

// 简单函数构造器
CasADiInterface(casadi_simple_function_t casadiFunction,
                size_t variableDim, std::string modelName,
                std::string folderName = "/tmp/ocs2",
                std::vector<std::string> compileFlags = {"-O3", "-g", "-march=native", "-mtune=native", "-ffast-math"});
```

### 主要方法

```cpp
// 模型管理
void createModels(ApproximationOrder order = ApproximationOrder::Second, bool verbose = true);
void loadModels(bool verbose = true);
void loadModelsIfAvailable(ApproximationOrder order = ApproximationOrder::Second, bool verbose = true);

// 函数计算
vector_t getFunctionValue(const vector_t& x, const vector_t& p = vector_t(0)) const;
matrix_t getJacobian(const vector_t& x, const vector_t& p = vector_t(0)) const;
matrix_t getHessian(size_t outputIndex, const vector_t& x, const vector_t& p = vector_t(0)) const;
matrix_t getHessian(const vector_t& w, const vector_t& x, const vector_t& p = vector_t(0)) const;
ScalarFunctionQuadraticApproximation getGaussNewtonApproximation(const vector_t& x, const vector_t& p = vector_t(0)) const;

// 信息查询
size_t getRangeDim() const;
size_t getVariableDim() const;
size_t getParameterDim() const;
bool isModelsLoaded() const;
```

## 与CppAdInterface的对比

| 功能 | CppAdInterface | CasADiInterface | 优势 |
|------|----------------|-----------------|------|
| 自动微分 | ✅ CppAD | ✅ CasADi | 更强大的符号计算 |
| 稀疏矩阵 | ⚠️ 有限支持 | ✅ 原生支持 | 更高效的大规模问题处理 |
| 代码生成 | ✅ C++ | ✅ C/C++ | 更灵活的代码生成选项 |
| 求解器集成 | ⚠️ 基础 | ✅ 广泛支持 | 更好的优化求解器集成 |
| 数值稳定性 | ✅ 良好 | ✅ 优秀 | 更好的数值性能 |
| 符号操作 | ❌ 不支持 | ✅ 强大 | 支持符号简化和优化 |

## 编译要求

### 依赖项
- **CasADi** >= 3.5.0
- **Eigen3** >= 3.3.0
- **Boost** >= 1.65.0 (filesystem, system)
- **C++17** 或更高版本

### 编译选项
```bash
# 编译示例
g++ -std=c++17 \
    -I/path/to/ocs2/include \
    -I/path/to/casadi/include \
    -I/path/to/eigen3 \
    CasADiInterface_example.cpp CasADiInterface.cpp \
    -lcasadi -lboost_filesystem -lboost_system \
    -o casadi_example
```

## 性能优化建议

### 1. 模型缓存
```cpp
// 优先加载已有模型
interface.loadModelsIfAvailable();  // 而不是总是createModels()
```

### 2. 合适的近似阶数
```cpp
// 只需要一阶导数时
interface.createModels(CasADiInterface::ApproximationOrder::First);
// 只需要函数值时
interface.createModels(CasADiInterface::ApproximationOrder::Zero);
```

### 3. 编译优化
```cpp
// 使用优化编译选项（默认已包含高性能选项）
std::vector<std::string> flags = {"-O3", "-g", "-march=native", "-mtune=native", "-ffast-math"};
CasADiInterface interface(func, dim, "model", "/tmp", flags);
```

## 常见问题

### Q: 如何从CppAdInterface迁移？
A: 主要需要更改函数定义格式，从CppAD的AD类型改为CasADi的MX类型。API接口保持兼容。

### Q: 是否支持复数？
A: 目前只支持实数运算，这与CppAdInterface保持一致。

### Q: 性能如何？
A: 根据测试结果，CasADi的符号计算比手工解析计算慢约100倍，但提供了更强大的功能和更好的数值稳定性。对于复杂的非线性系统，CasADi的优势更加明显。

### Q: 可以与现有的CppAdInterface代码共存吗？
A: 是的，可以在同一项目中同时使用两种接口。

## 示例代码

详细的使用示例请参考 `CasADiInterface_example.cpp` 文件，包含：
- 简单函数示例
- 参数化函数示例  
- 向量值函数示例
- 模型加载示例

## 许可证

本代码遵循与OCS2相同的BSD-3-Clause许可证。

## 贡献

欢迎提交问题报告和改进建议。在提交代码前，请确保：
1. 代码符合项目的编码规范
2. 添加了适当的测试用例
3. 更新了相关文档

---

*最后更新：2024年* 