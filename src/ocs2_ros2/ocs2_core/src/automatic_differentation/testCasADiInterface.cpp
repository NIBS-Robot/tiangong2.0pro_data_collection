/******************************************************************************
Copyright (c) 2025, AstraBot Development Team. All rights reserved.

CasADiInterface Test Program
This program tests CasADiInterface functionality based on testCppAdInterface.cpp test cases
******************************************************************************/

#include <ocs2_core/automatic_differentiation/CasADiInterface.h>
#include <iostream>
#include <iomanip>
#include <cmath>
#include <cassert>

using namespace ocs2;

// Test tolerance for numerical comparisons
const double TEST_TOLERANCE = 1e-10;

// Helper function to check if two values are approximately equal
bool isApprox(double a, double b, double tolerance = TEST_TOLERANCE) {
    return std::abs(a - b) < tolerance;
}

// Helper function to check if two vectors are approximately equal
bool isApprox(const vector_t& a, const vector_t& b, double tolerance = TEST_TOLERANCE) {
    if (a.size() != b.size()) return false;
    return (a - b).norm() < tolerance;
}

// Helper function to check if two matrices are approximately equal
bool isApprox(const matrix_t& a, const matrix_t& b, double tolerance = TEST_TOLERANCE) {
    if (a.rows() != b.rows() || a.cols() != b.cols()) return false;
    return (a - b).norm() < tolerance;
}

// Test class for non-parameterized functions (equivalent to CommonCppAdNoParameterFixture)
class CasADiNoParameterTest {
public:
    static const size_t variableDim_ = 3;
    static const size_t rangeDim_ = 1;
    static const size_t parameterDim_ = 0;

    // CasADi function implementation: y = x(0) + 0.5 * x(0) * x(1) + 2.0 * x(0) * x(1) * x(2)
    static casadi::MX funImpl(const casadi::MX& x) {
        return x(0) + 0.5 * x(0) * x(1) + 2.0 * x(0) * x(1) * x(2);
    }

    // Reference function for validation
    static vector_t testFun(const vector_t& x) {
        vector_t y(rangeDim_);
        y(0) = x(0) + 0.5 * x(0) * x(1) + 2.0 * x(0) * x(1) * x(2);
        return y;
    }

    // Reference Jacobian for validation
    static matrix_t testJacobian(const vector_t& x) {
        matrix_t jacobian(rangeDim_, variableDim_);
        // y(0):
        jacobian(0, 0) = 1.0 + 0.5 * x(1) + 2.0 * x(1) * x(2);
        jacobian(0, 1) = 0.5 * x(0) + 2.0 * x(0) * x(2);
        jacobian(0, 2) = 2.0 * x(0) * x(1);
        return jacobian;
    }

    // Reference Hessian for validation
    static matrix_t testHessian(const vector_t& x) {
        matrix_t hessian(variableDim_, variableDim_);
        hessian.setZero();

        hessian(0, 0) = 0.0;
        hessian(0, 1) = 0.5 + 2.0 * x(2);
        hessian(1, 0) = hessian(0, 1);
        hessian(0, 2) = 2.0 * x(1);
        hessian(2, 0) = hessian(0, 2);
        hessian(1, 1) = 0.0;
        hessian(1, 2) = 2.0 * x(0);
        hessian(2, 1) = hessian(1, 2);
        hessian(2, 2) = 0.0;

        return hessian;
    }
};

// Test class for parameterized functions (equivalent to CommonCppAdParameterizedFixture)
class CasADiParameterizedTest {
public:
    static const size_t variableDim_ = 2;
    static const size_t rangeDim_ = 2;
    static const size_t parameterDim_ = 1;

    // CasADi parameterized function implementation:
    // y(0) = x(0) + 0.5 * x(0) * x(1) + 2.0 * p(0) * x(1) * x(1)
    // y(1) = x(0) * x(0) * x(1) / 2.0
    static casadi::MX funImpl(const casadi::MX& x, const casadi::MX& p) {
        casadi::MX y = casadi::MX::zeros(2);
        y(0) = x(0) + 0.5 * x(0) * x(1) + 2.0 * p(0) * x(1) * x(1);
        y(1) = x(0) * x(0) * x(1) / 2.0;
        return y;
    }

    // Reference function for validation
    static vector_t testFun(const vector_t& x, const vector_t& p) {
        vector_t y(rangeDim_);
        y(0) = x(0) + 0.5 * x(0) * x(1) + 2.0 * p(0) * x(1) * x(1);
        y(1) = x(0) * x(0) * x(1) / 2.0;
        return y;
    }

    // Reference Jacobian for validation
    static matrix_t testJacobian(const vector_t& x, const vector_t& p) {
        matrix_t jacobian(rangeDim_, variableDim_);
        // y(0):
        jacobian(0, 0) = 1.0 + 0.5 * x(1);
        jacobian(0, 1) = 0.5 * x(0) + 4.0 * p(0) * x(1);
        // y(1):
        jacobian(1, 0) = x(0) * x(1);
        jacobian(1, 1) = x(0) * x(0) / 2.0;
        return jacobian;
    }

    // Reference Hessian for validation
    static matrix_t testHessian(int outputIndex, const vector_t& x, const vector_t& p) {
        matrix_t hessian(variableDim_, variableDim_);

        switch (outputIndex) {
            case 0:
                hessian(0, 0) = 0.0;
                hessian(0, 1) = 0.5;
                hessian(1, 0) = hessian(0, 1);
                hessian(1, 1) = 4.0 * p(0);
                break;
            case 1:
                hessian(0, 0) = x(1);
                hessian(0, 1) = x(0);
                hessian(1, 0) = hessian(0, 1);
                hessian(1, 1) = 0.0;
                break;
        }

        return hessian;
    }
};

// Test function for non-parameterized case
bool testModelGenerationNoParameter() {
    std::cout << "\n=== 测试1: 无参数函数模型生成 ===" << std::endl;
    
    try {
        CasADiInterface adInterface(CasADiNoParameterTest::funImpl, 
                                   CasADiNoParameterTest::variableDim_, 
                                   "testModelWithoutParameters");

        std::cout << "创建模型..." << std::endl;
        adInterface.createModels(CasADiInterface::ApproximationOrder::Second, true);
        
        // Generate random test point
        vector_t x = vector_t::Random(CasADiNoParameterTest::variableDim_);
        std::cout << "测试点 x = " << x.transpose() << std::endl;

        // Test function value
        vector_t computed_f = adInterface.getFunctionValue(x);
        vector_t reference_f = CasADiNoParameterTest::testFun(x);
        std::cout << "函数值 - 计算: " << computed_f[0] << ", 参考: " << reference_f[0] << std::endl;
        
        if (!isApprox(computed_f, reference_f)) {
            std::cerr << "❌ 函数值测试失败!" << std::endl;
            return false;
        }
        std::cout << "✅ 函数值测试通过" << std::endl;

        // Test Jacobian
        matrix_t computed_jac = adInterface.getJacobian(x);
        matrix_t reference_jac = CasADiNoParameterTest::testJacobian(x);
        std::cout << "雅可比矩阵 - 计算:\n" << computed_jac << std::endl;
        std::cout << "雅可比矩阵 - 参考:\n" << reference_jac << std::endl;
        
        if (!isApprox(computed_jac, reference_jac)) {
            std::cerr << "❌ 雅可比矩阵测试失败!" << std::endl;
            return false;
        }
        std::cout << "✅ 雅可比矩阵测试通过" << std::endl;

        // Test Hessian
        matrix_t computed_hess = adInterface.getHessian(0, x);
        matrix_t reference_hess = CasADiNoParameterTest::testHessian(x);
        std::cout << "海塞矩阵 - 计算:\n" << computed_hess << std::endl;
        std::cout << "海塞矩阵 - 参考:\n" << reference_hess << std::endl;
        
        if (!isApprox(computed_hess, reference_hess)) {
            std::cerr << "❌ 海塞矩阵测试失败!" << std::endl;
            return false;
        }
        std::cout << "✅ 海塞矩阵测试通过" << std::endl;

        // Test Gauss-Newton approximation
        const auto gnApprox = adInterface.getGaussNewtonApproximation(x);
        double expected_f = 0.5 * reference_f.squaredNorm();
        vector_t expected_dfdx = reference_jac.transpose() * reference_f;
        matrix_t expected_dfdxx = reference_jac.transpose() * reference_jac;

        std::cout << "Gauss-Newton 近似:" << std::endl;
        std::cout << "  值 - 计算: " << gnApprox.f << ", 期望: " << expected_f << std::endl;
        std::cout << "  梯度 - 计算: " << gnApprox.dfdx.transpose() << std::endl;
        std::cout << "  梯度 - 期望: " << expected_dfdx.transpose() << std::endl;
        
        if (!isApprox(gnApprox.f, expected_f)) {
            std::cerr << "❌ Gauss-Newton值测试失败!" << std::endl;
            return false;
        }
        if (!isApprox(gnApprox.dfdx, expected_dfdx)) {
            std::cerr << "❌ Gauss-Newton梯度测试失败!" << std::endl;
            return false;
        }
        if (!isApprox(gnApprox.dfdxx, expected_dfdxx)) {
            std::cerr << "❌ Gauss-Newton海塞矩阵测试失败!" << std::endl;
            return false;
        }
        std::cout << "✅ Gauss-Newton近似测试通过" << std::endl;

        return true;
    } catch (const std::exception& e) {
        std::cerr << "❌ 测试异常: " << e.what() << std::endl;
        return false;
    }
}

// Test function for parameterized case
bool testModelGenerationParameterized() {
    std::cout << "\n=== 测试2: 参数化函数模型生成 ===" << std::endl;
    
    try {
        CasADiInterface adInterface(CasADiParameterizedTest::funImpl,
                                   CasADiParameterizedTest::variableDim_,
                                   CasADiParameterizedTest::parameterDim_,
                                   "testModelWithParameters");

        std::cout << "创建模型..." << std::endl;
        adInterface.createModels(CasADiInterface::ApproximationOrder::Second, true);
        
        // Generate random test points
        vector_t x = vector_t::Random(CasADiParameterizedTest::variableDim_);
        vector_t p = vector_t::Random(CasADiParameterizedTest::parameterDim_);
        std::cout << "测试点 x = " << x.transpose() << std::endl;
        std::cout << "参数 p = " << p.transpose() << std::endl;

        // Test function value
        vector_t computed_f = adInterface.getFunctionValue(x, p);
        vector_t reference_f = CasADiParameterizedTest::testFun(x, p);
        std::cout << "函数值 - 计算: " << computed_f.transpose() << std::endl;
        std::cout << "函数值 - 参考: " << reference_f.transpose() << std::endl;
        
        if (!isApprox(computed_f, reference_f)) {
            std::cerr << "❌ 函数值测试失败!" << std::endl;
            return false;
        }
        std::cout << "✅ 函数值测试通过" << std::endl;

        // Test Jacobian
        matrix_t computed_jac = adInterface.getJacobian(x, p);
        matrix_t reference_jac = CasADiParameterizedTest::testJacobian(x, p);
        std::cout << "雅可比矩阵 - 计算:\n" << computed_jac << std::endl;
        std::cout << "雅可比矩阵 - 参考:\n" << reference_jac << std::endl;
        
        if (!isApprox(computed_jac, reference_jac)) {
            std::cerr << "❌ 雅可比矩阵测试失败!" << std::endl;
            return false;
        }
        std::cout << "✅ 雅可比矩阵测试通过" << std::endl;

        // Test Hessian for each output
        for (int i = 0; i < CasADiParameterizedTest::rangeDim_; ++i) {
            matrix_t computed_hess = adInterface.getHessian(i, x, p);
            matrix_t reference_hess = CasADiParameterizedTest::testHessian(i, x, p);
            std::cout << "海塞矩阵[" << i << "] - 计算:\n" << computed_hess << std::endl;
            std::cout << "海塞矩阵[" << i << "] - 参考:\n" << reference_hess << std::endl;
            
            if (!isApprox(computed_hess, reference_hess)) {
                std::cerr << "❌ 海塞矩阵[" << i << "]测试失败!" << std::endl;
                return false;
            }
            std::cout << "✅ 海塞矩阵[" << i << "]测试通过" << std::endl;
        }

        // Test Gauss-Newton approximation
        const auto gnApprox = adInterface.getGaussNewtonApproximation(x, p);
        double expected_f = 0.5 * reference_f.squaredNorm();
        vector_t expected_dfdx = reference_jac.transpose() * reference_f;
        matrix_t expected_dfdxx = reference_jac.transpose() * reference_jac;

        std::cout << "Gauss-Newton 近似:" << std::endl;
        std::cout << "  值 - 计算: " << gnApprox.f << ", 期望: " << expected_f << std::endl;
        
        if (!isApprox(gnApprox.f, expected_f)) {
            std::cerr << "❌ Gauss-Newton值测试失败!" << std::endl;
            return false;
        }
        if (!isApprox(gnApprox.dfdx, expected_dfdx)) {
            std::cerr << "❌ Gauss-Newton梯度测试失败!" << std::endl;
            return false;
        }
        if (!isApprox(gnApprox.dfdxx, expected_dfdxx)) {
            std::cerr << "❌ Gauss-Newton海塞矩阵测试失败!" << std::endl;
            return false;
        }
        std::cout << "✅ Gauss-Newton近似测试通过" << std::endl;

        return true;
    } catch (const std::exception& e) {
        std::cerr << "❌ 测试异常: " << e.what() << std::endl;
        return false;
    }
}

// Test function for model loading
bool testLoadIfAvailable() {
    std::cout << "\n=== 测试3: 模型加载功能 ===" << std::endl;
    
    try {
        CasADiInterface adInterface(CasADiParameterizedTest::funImpl, 
                                   CasADiParameterizedTest::variableDim_, 
                                   CasADiParameterizedTest::parameterDim_,
                                   "testModelLoadIfAvailable");

        std::cout << "智能加载模型..." << std::endl;
        adInterface.loadModelsIfAvailable(CasADiInterface::ApproximationOrder::Second, true);
        
        // Generate random test points
        vector_t x = vector_t::Random(CasADiParameterizedTest::variableDim_);
        vector_t p = vector_t::Random(CasADiParameterizedTest::parameterDim_);
        std::cout << "测试点 x = " << x.transpose() << std::endl;
        std::cout << "参数 p = " << p.transpose() << std::endl;

        // Test all functionalities with loaded model
        vector_t computed_f = adInterface.getFunctionValue(x, p);
        vector_t reference_f = CasADiParameterizedTest::testFun(x, p);
        
        if (!isApprox(computed_f, reference_f)) {
            std::cerr << "❌ 加载模型函数值测试失败!" << std::endl;
            return false;
        }
        std::cout << "✅ 加载模型函数值测试通过" << std::endl;

        matrix_t computed_jac = adInterface.getJacobian(x, p);
        matrix_t reference_jac = CasADiParameterizedTest::testJacobian(x, p);
        
        if (!isApprox(computed_jac, reference_jac)) {
            std::cerr << "❌ 加载模型雅可比测试失败!" << std::endl;
            return false;
        }
        std::cout << "✅ 加载模型雅可比测试通过" << std::endl;

        // Test Gauss-Newton with loaded model
        const auto gnApprox = adInterface.getGaussNewtonApproximation(x, p);
        double expected_f = 0.5 * reference_f.squaredNorm();
        vector_t expected_dfdx = reference_jac.transpose() * reference_f;
        matrix_t expected_dfdxx = reference_jac.transpose() * reference_jac;

        if (!isApprox(gnApprox.f, expected_f) || 
            !isApprox(gnApprox.dfdx, expected_dfdx) ||
            !isApprox(gnApprox.dfdxx, expected_dfdxx)) {
            std::cerr << "❌ 加载模型Gauss-Newton测试失败!" << std::endl;
            return false;
        }
        std::cout << "✅ 加载模型Gauss-Newton测试通过" << std::endl;

        return true;
    } catch (const std::exception& e) {
        std::cerr << "❌ 测试异常: " << e.what() << std::endl;
        return false;
    }
}

// Performance comparison test
bool testPerformanceComparison() {
    std::cout << "\n=== 测试4: 性能对比 ===" << std::endl;
    
    try {
        const int numIterations = 1000;
        
        // Test 1: Interpreted mode (no code generation)
        std::cout << "\n--- 解释模式测试 ---" << std::endl;
        CasADiInterface adInterfaceInterpreted(CasADiParameterizedTest::funImpl,
                                              CasADiParameterizedTest::variableDim_,
                                              CasADiParameterizedTest::parameterDim_,
                                              "performanceTestInterpreted");
        
        adInterfaceInterpreted.createModels(CasADiInterface::ApproximationOrder::Second, false);
        
        vector_t x = vector_t::Random(CasADiParameterizedTest::variableDim_);
        vector_t p = vector_t::Random(CasADiParameterizedTest::parameterDim_);
        
        // Time CasADi computations (interpreted mode)
        auto start = std::chrono::high_resolution_clock::now();
        for (int i = 0; i < numIterations; ++i) {
            vector_t f = adInterfaceInterpreted.getFunctionValue(x, p);
            matrix_t jac = adInterfaceInterpreted.getJacobian(x, p);
            auto gn = adInterfaceInterpreted.getGaussNewtonApproximation(x, p);
        }
        auto end = std::chrono::high_resolution_clock::now();
        auto interpreted_time = std::chrono::duration_cast<std::chrono::microseconds>(end - start);

        // Test 2: Compiled mode (with code generation)
        std::cout << "\n--- 编译模式测试 ---" << std::endl;
        std::vector<std::string> compileFlags = {"-O3", "-march=native", "-mtune=native", "-ffast-math"};
        CasADiInterface adInterfaceCompiled(CasADiParameterizedTest::funImpl,
                                           CasADiParameterizedTest::variableDim_,
                                           CasADiParameterizedTest::parameterDim_,
                                           "performanceTestCompiled", "", compileFlags);
        
        adInterfaceCompiled.createModels(CasADiInterface::ApproximationOrder::Second, true);

        // Time CasADi computations (compiled mode)
        start = std::chrono::high_resolution_clock::now();
        for (int i = 0; i < numIterations; ++i) {
            vector_t f = adInterfaceCompiled.getFunctionValue(x, p);
            matrix_t jac = adInterfaceCompiled.getJacobian(x, p);
            auto gn = adInterfaceCompiled.getGaussNewtonApproximation(x, p);
        }
        end = std::chrono::high_resolution_clock::now();
        auto compiled_time = std::chrono::duration_cast<std::chrono::microseconds>(end - start);

        // Test 3: Reference analytical computation
        std::cout << "\n--- 解析计算测试 ---" << std::endl;
        start = std::chrono::high_resolution_clock::now();
        for (int i = 0; i < numIterations; ++i) {
            vector_t f = CasADiParameterizedTest::testFun(x, p);
            matrix_t jac = CasADiParameterizedTest::testJacobian(x, p);
            // Simulate Gauss-Newton computation
            vector_t gn_dfdx = jac.transpose() * f;
            matrix_t gn_dfdxx = jac.transpose() * jac;
        }
        end = std::chrono::high_resolution_clock::now();
        auto reference_time = std::chrono::duration_cast<std::chrono::microseconds>(end - start);
        
        // Performance analysis
        std::cout << "\n📊 性能对比结果 (" << numIterations << " 次迭代):" << std::endl;
        std::cout << "  解析计算时间:   " << std::setw(8) << reference_time.count() << " μs (基准)" << std::endl;
        std::cout << "  解释模式时间:   " << std::setw(8) << interpreted_time.count() << " μs" << std::endl;
        std::cout << "  编译模式时间:   " << std::setw(8) << compiled_time.count() << " μs" << std::endl;

        double interpreted_ratio = (double)interpreted_time.count() / reference_time.count();
        double compiled_ratio = (double)compiled_time.count() / reference_time.count();
        double speedup_ratio = (double)interpreted_time.count() / compiled_time.count();

        std::cout << "\n📈 性能比率分析:" << std::endl;
        std::cout << "  解释模式 vs 解析: " << std::fixed << std::setprecision(1) << interpreted_ratio << "x 慢" << std::endl;
        std::cout << "  编译模式 vs 解析: " << std::fixed << std::setprecision(1) << compiled_ratio << "x 慢" << std::endl;
        std::cout << "  编译模式加速比:   " << std::fixed << std::setprecision(1) << speedup_ratio << "x 提升" << std::endl;

        // Performance assessment
        if (speedup_ratio > 2.0) {
            std::cout << "🚀 代码生成显著提升性能!" << std::endl;
        } else if (speedup_ratio > 1.2) {
            std::cout << "✅ 代码生成提升性能" << std::endl;
        } else {
            std::cout << "⚠️  代码生成提升有限" << std::endl;
        }
        
        std::cout << "✅ 性能测试完成" << std::endl;
        return true;
    } catch (const std::exception& e) {
        std::cerr << "❌ 性能测试异常: " << e.what() << std::endl;
        return false;
    }
}

int main() {
    std::cout << "========================================" << std::endl;
    std::cout << "    CasADiInterface 测试程序" << std::endl;
    std::cout << "========================================" << std::endl;
    
    // Set output precision
    std::cout << std::fixed << std::setprecision(6);
    
    bool allTestsPassed = true;
    
    // Run all tests
    allTestsPassed &= testModelGenerationNoParameter();
    allTestsPassed &= testModelGenerationParameterized();
    allTestsPassed &= testLoadIfAvailable();
    allTestsPassed &= testPerformanceComparison();
    
    // Print final results
    std::cout << "\n========================================" << std::endl;
    if (allTestsPassed) {
        std::cout << "🎉 所有测试通过! CasADiInterface工作正常." << std::endl;
        std::cout << "========================================" << std::endl;
        return 0;
    } else {
        std::cout << "❌ 部分测试失败! 请检查实现." << std::endl;
        std::cout << "========================================" << std::endl;
        return 1;
    }
}

/*
编译和运行说明:

1. 编译:
g++ -std=c++17 \
    -I/path/to/ocs2/include \
    -I/path/to/casadi/include \
    -I/path/to/eigen3 \
    testCasADiInterface.cpp CasADiInterface.cpp \
    -lcasadi -lboost_filesystem -lboost_system \
    -o test_casadi

2. 运行:
./test_casadi

3. 预期输出:
- 每个测试的详细结果
- 数值比较验证
- 性能对比数据
- 最终测试结果总结
*/ 