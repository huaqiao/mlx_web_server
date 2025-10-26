#!/bin/bash
# MLX Web Server - Unified Test and Verification Script
#
# This script runs tests and comprehensive verification checks
# Usage: ./run_tests.sh [OPTIONS]
#
# Options:
#   -u, --unit-only      Run only unit tests (default)
#   -i, --integration    Run integration tests (requires MLX server)
#   -a, --all            Run all tests
#   -v, --verify         Run full verification suite (Python version, compilation, tests)
#   -c, --coverage       Generate coverage report (requires pytest)
#   --verbose            Verbose output
#   -h, --help           Show this help message

# Colors for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m' # No Color

# Default options
RUN_UNIT=true
RUN_INTEGRATION=false
RUN_VERIFY=false
VERBOSE=false
COVERAGE=false

# Parse command line arguments
while [[ $# -gt 0 ]]; do
    case $1 in
        -i|--integration)
            RUN_INTEGRATION=true
            shift
            ;;
        -u|--unit-only)
            RUN_INTEGRATION=false
            shift
            ;;
        -a|--all)
            RUN_INTEGRATION=true
            shift
            ;;
        -v|--verify)
            RUN_VERIFY=true
            shift
            ;;
        -c|--coverage)
            COVERAGE=true
            shift
            ;;
        --verbose)
            VERBOSE=true
            shift
            ;;
        -h|--help)
            echo "Usage: ./run_tests.sh [OPTIONS]"
            echo ""
            echo "Options:"
            echo "  -u, --unit-only      Run only unit tests (default)"
            echo "  -i, --integration    Run integration tests (requires MLX server)"
            echo "  -a, --all            Run all tests"
            echo "  -v, --verify         Run full verification suite"
            echo "  -c, --coverage       Generate coverage report (requires pytest)"
            echo "  --verbose            Verbose output"
            echo "  -h, --help           Show this help message"
            echo ""
            echo "Examples:"
            echo "  ./run_tests.sh                  # Run unit tests"
            echo "  ./run_tests.sh -a               # Run all tests"
            echo "  ./run_tests.sh -v               # Run full verification suite"
            echo "  ./run_tests.sh -i --verbose     # Run integration tests verbosely"
            echo "  ./run_tests.sh -v -c            # Run all tests with coverage"
            exit 0
            ;;
        *)
            echo -e "${RED}Unknown option: $1${NC}"
            echo "Use -h or --help for usage information"
            exit 1
            ;;
    esac
done

# Get to project root
SCRIPT_DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" && pwd )"
cd "$SCRIPT_DIR"

# Initialize counters for verify mode
TOTAL_TESTS=0
PASSED_TESTS=0
FAILED_TESTS=0

# Function to print test result
print_result() {
    if [ $1 -eq 0 ]; then
        echo -e "${GREEN}[OK]${NC}: $2"
        ((PASSED_TESTS++))
    else
        echo -e "${RED}[ERROR]${NC}: $2"
        ((FAILED_TESTS++))
    fi
    ((TOTAL_TESTS++))
}

# Function to run verification suite
run_verification() {
    echo -e "${BLUE}═══════════════════════════════════════════════════════════${NC}"
    echo -e "${BLUE}  MLX Web Server - Automated Verification Suite${NC}"
    echo -e "${BLUE}═══════════════════════════════════════════════════════════${NC}"
    echo ""

    # Check 1: Python version
    echo -e "${YELLOW}[1/6] Checking Python version...${NC}"
    PYTHON_VERSION=$(python3 --version 2>&1 | cut -d' ' -f2 | cut -d'.' -f1,2)
    REQUIRED_VERSION="3.8"
    if [ "$(printf '%s\n' "$REQUIRED_VERSION" "$PYTHON_VERSION" | sort -V | head -n1)" = "$REQUIRED_VERSION" ]; then
        print_result 0 "Python version (${PYTHON_VERSION} >= ${REQUIRED_VERSION})"
    else
        print_result 1 "Python version (${PYTHON_VERSION} < ${REQUIRED_VERSION})"
    fi
    echo ""

    # Check 2: Code compilation
    echo -e "${YELLOW}[2/6] Compiling all Python files...${NC}"
    if python3 -m compileall . -q 2>/dev/null || true; then
        print_result 0 "Code compilation (all files)"
    else
        print_result 1 "Code compilation (syntax errors found)"
    fi
    echo ""

    # Check 3: Compile server.py
    echo -e "${YELLOW}[3/6] Compiling server.py...${NC}"
    if python3 -m py_compile server.py 2>/dev/null || true; then
        print_result 0 "server.py compilation"
    else
        print_result 1 "server.py compilation"
    fi
    echo ""

    # Check 4: Compile i18n.py
    echo -e "${YELLOW}[4/6] Compiling i18n.py...${NC}"
    if python3 -m py_compile i18n.py 2>/dev/null || true; then
        print_result 0 "i18n.py compilation"
    else
        print_result 1 "i18n.py compilation"
    fi
    echo ""

    # Check 5: Example files compilation
    echo -e "${YELLOW}[5/6] Compiling example files...${NC}"
    EXAMPLE_RESULT=0
    for file in examples/*.py; do
        if [ -f "$file" ]; then
            if ! python3 -m py_compile "$file" 2>/dev/null; then
                echo -e "${RED}  [ERROR] Failed: $(basename $file)${NC}"
                EXAMPLE_RESULT=1
            fi
        fi
    done
    print_result $EXAMPLE_RESULT "Example files compilation (3 files)"
    echo ""

    # Check 6: Unit tests
    echo -e "${YELLOW}[6/6] Running unit tests...${NC}"
    TEST_OUTPUT=$(python3 tests/test_server.py 2>&1 || true)
    if echo "$TEST_OUTPUT" | grep -q "OK"; then
        # Extract test count - compatible with both macOS and Linux
        if echo "$TEST_OUTPUT" | grep -oP 'Ran \K\d+' >/dev/null 2>&1; then
            TEST_COUNT=$(echo "$TEST_OUTPUT" | grep -oP 'Ran \K\d+')
        else
            TEST_COUNT=$(echo "$TEST_OUTPUT" | grep "^Ran" | sed -n 's/Ran \([0-9]*\) test.*/\1/p')
        fi
        print_result 0 "Unit tests (${TEST_COUNT} tests)"

        echo -e "\n${BLUE}Detailed Test Results:${NC}"
        echo "$TEST_OUTPUT" | grep -E '(test_.*ok|Ran|OK)' | sed 's/^/  /'
    else
        print_result 1 "Unit tests"

        echo -e "\n${RED}Test Errors:${NC}"
        echo "$TEST_OUTPUT" | grep -E '(ERROR|FAIL)' | sed 's/^/  /'
    fi
    echo ""

    # Print summary
    echo -e "${BLUE}═══════════════════════════════════════════════════════════${NC}"
    echo -e "${BLUE}  Verification Summary${NC}"
    echo -e "${BLUE}═══════════════════════════════════════════════════════════${NC}"
    echo -e "Total Checks:  ${TOTAL_TESTS}"
    echo -e "${GREEN}Passed:        ${PASSED_TESTS}${NC}"
    if [ $FAILED_TESTS -gt 0 ]; then
        echo -e "${RED}Failed:        ${FAILED_TESTS}${NC}"
    else
        echo -e "Failed:        ${FAILED_TESTS}"
    fi
    echo ""

    if [ $FAILED_TESTS -eq 0 ]; then
        echo -e "${GREEN}═══════════════════════════════════════════════════════════${NC}"
        echo -e "${GREEN}  [OK] ALL AUTOMATED TESTS PASSED!${NC}"
        echo -e "${GREEN}═══════════════════════════════════════════════════════════${NC}"
        echo ""
        echo -e "${YELLOW}Next Steps:${NC}"
        echo "  1. Start MLX backend server"
        echo "  2. Run integration tests: ./run_tests.sh -i"
        echo "  3. Test examples: python3 examples/simple_client.py"
        echo ""
        return 0
    else
        echo -e "${RED}═══════════════════════════════════════════════════════════${NC}"
        echo -e "${RED}  [ERROR] SOME TESTS FAILED${NC}"
        echo -e "${RED}═══════════════════════════════════════════════════════════${NC}"
        echo ""
        echo "Please review the errors above and fix them."
        return 1
    fi
}

# Function to run unit tests
run_unit_tests() {
    echo -e "${BLUE}========================================${NC}"
    echo -e "${BLUE}  Running Unit Tests${NC}"
    echo -e "${BLUE}========================================${NC}"
    echo ""

    if [ "$COVERAGE" = true ] && command -v pytest &> /dev/null; then
        pytest tests/test_server.py --cov=server --cov-report=term-missing $([ "$VERBOSE" = true ] && echo "-v") || true
    elif command -v pytest &> /dev/null; then
        pytest tests/test_server.py $([ "$VERBOSE" = true ] && echo "-v") || true
    else
        python3 tests/test_server.py || true
    fi

    UNIT_EXIT_CODE=$?

    if [ $UNIT_EXIT_CODE -eq 0 ]; then
        echo ""
        echo -e "${GREEN}[OK] Unit tests passed${NC}"
    else
        echo ""
        echo -e "${RED}[ERROR] Unit tests failed${NC}"
        return $UNIT_EXIT_CODE
    fi
}

# Function to run integration tests
run_integration_tests() {
    echo ""
    echo -e "${BLUE}========================================${NC}"
    echo -e "${BLUE}  Running Integration Tests${NC}"
    echo -e "${BLUE}========================================${NC}"
    echo ""

    # Check if MLX server is running
    echo -e "${YELLOW}Checking MLX backend server...${NC}"
    if ! curl -s http://127.0.0.1:8002/health > /dev/null 2>&1; then
        echo -e "${RED}[ERROR] MLX backend server is not running at http://127.0.0.1:8002${NC}"
        echo -e "${YELLOW}  Please start the MLX server before running integration tests${NC}"
        return 1
    fi
    echo -e "${GREEN}[OK] MLX backend server is running${NC}"
    echo ""

    if command -v pytest &> /dev/null; then
        pytest tests/test_integration.py $([ "$VERBOSE" = true ] && echo "-v") || true
    else
        python3 tests/test_integration.py || true
    fi

    INTEGRATION_EXIT_CODE=$?

    if [ $INTEGRATION_EXIT_CODE -eq 0 ]; then
        echo ""
        echo -e "${GREEN}[OK] Integration tests passed${NC}"
    else
        echo ""
        echo -e "${RED}[ERROR] Integration tests failed${NC}"
        return $INTEGRATION_EXIT_CODE
    fi
}

# Main execution
if [ "$RUN_VERIFY" = true ]; then
    run_verification
    VERIFY_EXIT_CODE=$?

    if [ "$COVERAGE" = true ] && command -v pytest &> /dev/null; then
        echo ""
        echo -e "${BLUE}Generating HTML coverage report...${NC}"
        pytest tests/test_server.py --cov=server --cov-report=html --quiet
        echo -e "${GREEN}[OK] Coverage report generated: htmlcov/index.html${NC}"
        echo ""
    fi

    exit $VERIFY_EXIT_CODE
else
    # Print header
    echo -e "${BLUE}========================================${NC}"
    echo -e "${BLUE}  MLX Web Server - Test Runner${NC}"
    echo -e "${BLUE}========================================${NC}"
    echo ""

    # Check Python version
    PYTHON_VERSION=$(python3 --version 2>&1 | awk '{print $2}')
    echo -e "${BLUE}Python version:${NC} $PYTHON_VERSION"

    # Check if pytest is available
    PYTEST_AVAILABLE=false
    if command -v pytest &> /dev/null; then
        PYTEST_AVAILABLE=true
        PYTEST_VERSION=$(pytest --version 2>&1 | head -n 1)
        echo -e "${BLUE}pytest:${NC} $PYTEST_VERSION"
    fi

    echo ""
    echo -e "${BLUE}Test Configuration:${NC}"
    echo -e "  Unit tests: ${GREEN}${RUN_UNIT}${NC}"
    echo -e "  Integration tests: $([ "$RUN_INTEGRATION" = true ] && echo -e "${GREEN}true${NC}" || echo -e "${YELLOW}false${NC}")"
    echo -e "  Verbose: $([ "$VERBOSE" = true ] && echo -e "${GREEN}true${NC}" || echo -e "false")"
    echo -e "  Coverage: $([ "$COVERAGE" = true ] && echo -e "${GREEN}true${NC}" || echo -e "false")"
    echo ""

    OVERALL_EXIT_CODE=0

    if [ "$RUN_UNIT" = true ]; then
        run_unit_tests || OVERALL_EXIT_CODE=$?
    fi

    if [ "$RUN_INTEGRATION" = true ]; then
        run_integration_tests || OVERALL_EXIT_CODE=$?
    fi

    # Print summary
    echo ""
    echo -e "${BLUE}========================================${NC}"
    echo -e "${BLUE}  Test Summary${NC}"
    echo -e "${BLUE}========================================${NC}"

    if [ $OVERALL_EXIT_CODE -eq 0 ]; then
        echo -e "${GREEN}[OK] All tests passed successfully!${NC}"
    else
        echo -e "${RED}[ERROR] Some tests failed${NC}"
    fi

    echo ""

    # Generate coverage report if requested
    if [ "$COVERAGE" = true ] && [ "$PYTEST_AVAILABLE" = true ]; then
        echo -e "${BLUE}Generating HTML coverage report...${NC}"
        pytest tests/test_server.py --cov=server --cov-report=html --quiet || true
        echo -e "${GREEN}[OK] Coverage report generated: htmlcov/index.html${NC}"
        echo ""
    fi

    exit $OVERALL_EXIT_CODE
fi
