#!/bin/bash

# LM Studio Benchmark Script
# Tests 500 requests with various prompt types and lengths to identify chunked encoding EOF issues

set -e

# Configuration
LMSTUDIO_URL="http://localhost:1234"
TOTAL_REQUESTS=500
MODEL="openai/gpt-oss-20b"

# Statistics
declare -A stats=(
    ["success"]=0
    ["chunked_eof_error"]=0
    ["connection_error"]=0
    ["timeout_error"]=0
    ["other_error"]=0
    ["total_time"]=0
)

# Prompt templates of different sizes and complexities
declare -a SHORT_PROMPTS=(
    "Hello"
    "What is 2+2?"
    "Tell me a joke"
    "How are you?"
    "What is AI?"
)

declare -a MEDIUM_PROMPTS=(
    "Explain quantum computing in simple terms for beginners"
    "Write a short story about a robot who falls in love with a human"
    "Describe the process of photosynthesis in plants"
    "What are the main differences between Python and JavaScript?"
    "Explain how machine learning algorithms work"
)

declare -a LONG_PROMPTS=(
    "Write a comprehensive guide to building a REST API with authentication, including database design, security best practices, and deployment strategies. Include code examples in Python using FastAPI and SQLAlchemy."
    "Create a detailed business plan for a sustainable energy startup that focuses on solar panel installation and maintenance. Include market analysis, financial projections, marketing strategy, and operational plan."
    "Develop a curriculum for a 12-week web development bootcamp that covers HTML, CSS, JavaScript, React, Node.js, and database design. Include weekly learning objectives, project assignments, and assessment methods."
    "Write a detailed technical specification for a distributed microservices architecture that handles real-time data processing, including service discovery, load balancing, circuit breakers, distributed tracing, and container orchestration. Include diagrams and implementation considerations."
    "Create a comprehensive research paper on the environmental impact of cryptocurrency mining, including carbon footprint analysis, energy consumption patterns, alternative consensus mechanisms, and regulatory frameworks. Include statistical data and future projections."
    "Develop a full-stack application architecture document for a social media platform that supports real-time messaging, content moderation, recommendation algorithms, and scalable user management. Include database schema design, API specifications, and security considerations."
    "Write an in-depth analysis of quantum computing applications in cryptography, including Shor's algorithm, Grover's algorithm, post-quantum cryptography standards, and the current state of quantum-resistant algorithms. Include mathematical proofs and practical implementations."
    "Create a detailed deployment strategy for a machine learning platform that includes model training pipelines, A/B testing frameworks, feature stores, model monitoring, and automated retraining systems. Include infrastructure requirements and cost optimization strategies."
)

declare -a CONVERSATION_PROMPTS=(
    "Let's have a conversation about climate change. Start by explaining what climate change is, then discuss its causes, effects, and potential solutions. I'll ask follow-up questions."
    "I want to learn about astronomy. Begin with an overview of our solar system, then explain stars, galaxies, and the Big Bang theory. Make it interactive so I can ask questions."
    "Help me understand machine learning. Start with basic concepts, then explain different types of ML algorithms, and finally discuss real-world applications. I might ask for clarifications."
)

declare -a STRESS_PROMPTS=(
    "Write a complete novel outline for a science fiction story about artificial intelligence achieving consciousness in the year 2045. Include detailed character development, plot arcs, world-building elements, themes of ethics and consciousness, multiple subplots, and a comprehensive chapter-by-chapter breakdown. The story should explore the implications of AI sentience on human society, relationships, and the future of technology. Include specific scenes, dialogue examples, and character motivations."
    "Create a comprehensive analysis and redesign of the entire United States healthcare system. Include detailed proposals for universal coverage, cost reduction strategies, medical education reform, pharmaceutical pricing controls, preventive care initiatives, telemedicine integration, AI-assisted diagnostics, blockchain for medical records, rural healthcare solutions, mental health parity, long-term care funding, and international comparison studies. Provide specific legislation drafts, implementation timelines, budget projections, and stakeholder impact assessments."
    "Develop a detailed master plan for colonizing Mars that includes spacecraft design specifications, habitat construction blueprints, life support systems engineering, psychological preparation for long-duration spaceflight, economic models for self-sustaining colonies, governance structures, interplanetary transportation networks, resource extraction and processing, scientific research facilities, education systems for Martian-born children, and contingency plans for various failure scenarios. Include timelines from 2030-2100, cost estimates, technological requirements, and international cooperation frameworks."
)

# Function to send a single request
send_request() {
    local prompt="$1"
    local request_type="$2"
    local request_id="$3"

    local start_time=$(date +%s%3N)

    # Create JSON payload
    local payload
    payload=$(cat <<EOF
{
    "model": "$MODEL",
    "input": "$prompt",
    "stream": true,
    "temperature": 0.7,
    "max_tokens": 1000
}
EOF
    )

    echo "[$request_id] Sending $request_type request (length: ${#prompt} chars)..."

    # Send request and capture response
    local response
    local exit_code
    local error_msg=""

    # Use curl with timeout to prevent hanging requests (5 minute timeout)
    exec 3>&1 4>&2
    response=$(curl -s -w "%{http_code}" \
        --max-time 300 \
        -X POST \
        -H "Content-Type: application/json" \
        -d "$payload" \
        "$LMSTUDIO_URL/v1/responses" 2>&4)
    exit_code=$?
    exec 3>&- 4>&-

    local end_time=$(date +%s%3N)
    local duration=$((end_time - start_time))

    # Extract HTTP status code (last 3 characters)
    local http_code=${response: -3}
    local response_body=${response:0:${#response}-3}

    # Check for specific errors
    if [ $exit_code -ne 0 ]; then
        error_msg="Curl exit code: $exit_code"
        stats["connection_error"]=$((stats["connection_error"] + 1))
    elif [[ "$response_body" == *"unexpected EOF during chunk size line"* ]]; then
        error_msg="Chunked EOF error detected"
        stats["chunked_eof_error"]=$((stats["chunked_eof_error"] + 1))
    elif [[ "$response_body" == *"Connection timed out"* ]] || [[ "$response_body" == *"timeout"* ]]; then
        error_msg="Timeout error"
        stats["timeout_error"]=$((stats["timeout_error"] + 1))
    elif [ "$http_code" != "200" ]; then
        error_msg="HTTP $http_code"
        stats["other_error"]=$((stats["other_error"] + 1))
    else
        stats["success"]=$((stats["success"] + 1))
    fi

    stats["total_time"]=$((stats["total_time"] + duration))

    # Log result
    if [ -n "$error_msg" ]; then
        echo "[$request_id] FAILED: $error_msg (${duration}ms)"
        # Save error details for analysis
        echo "[$request_id] $request_type | $error_msg | ${duration}ms | ${#prompt} chars" >> errors.log
    else
        echo "[$request_id] SUCCESS: HTTP $http_code (${duration}ms)"
    fi
}

# Function to get random prompt from array
get_random_prompt() {
    local prompt_array_name="$1"
    local -n prompts_ref="$prompt_array_name"
    local index=$((RANDOM % ${#prompts_ref[@]}))
    echo "${prompts_ref[$index]}"
}

# Function to run benchmark
run_benchmark() {
    echo "Starting LM Studio Benchmark: $TOTAL_REQUESTS requests"
    echo "Model: $MODEL"
    echo "Endpoint: $LMSTUDIO_URL/v1/responses"
    echo "=========================================="
    echo "Request distribution: 15% SHORT, 25% MEDIUM, 25% LONG, 10% CONVERSATION, 25% STRESS (for slow PP testing)"
    echo ""

    # Clear previous error log
    > errors.log

    local start_benchmark=$(date +%s)
    local last_progress_time=$start_benchmark

    for ((i=1; i<=TOTAL_REQUESTS; i++)); do
        # Determine request type based on distribution
        local request_type
        local prompt

        case $((RANDOM % 20)) in
            0|1|2) # 15% short prompts
                request_type="SHORT"
                prompt=$(get_random_prompt SHORT_PROMPTS)
                ;;
            3|4|5|6|7) # 25% medium prompts
                request_type="MEDIUM"
                prompt=$(get_random_prompt MEDIUM_PROMPTS)
                ;;
            8|9|10|11|12) # 25% long prompts
                request_type="LONG"
                prompt=$(get_random_prompt LONG_PROMPTS)
                ;;
            13|14) # 10% conversation starters
                request_type="CONVERSATION"
                prompt=$(get_random_prompt CONVERSATION_PROMPTS)
                ;;
            15|16|17|18|19) # 25% stress tests (for slow PP testing)
                request_type="STRESS"
                prompt=$(get_random_prompt STRESS_PROMPTS)
                ;;
        esac

        send_request "$prompt" "$request_type" "$i"

        # Progress reporting every 10 requests or every 30 seconds
        local current_time=$(date +%s)
        if (( i % 10 == 0 )) || (( current_time - last_progress_time >= 30 )); then
            local elapsed=$((current_time - start_benchmark))
            local progress=$((i * 100 / TOTAL_REQUESTS))
            echo "Progress: $i/$TOTAL_REQUESTS requests completed (${progress}%) - ${elapsed}s elapsed"
            last_progress_time=$current_time
        fi

        # Small delay between requests to avoid overwhelming the server
        sleep 0.1
    done

    local end_benchmark=$(date +%s)
    local total_duration=$((end_benchmark - start_benchmark))

    # Print results
    print_results "$total_duration"
}

# Function to print results
print_results() {
    local total_duration="$1"
    local actual_requests=$((stats["success"] + stats["chunked_eof_error"] + stats["connection_error"] + stats["timeout_error"] + stats["other_error"]))

    if [ $actual_requests -eq 0 ]; then
        echo "No requests completed yet."
        return
    fi

    local avg_time=$((stats["total_time"] / actual_requests))

    echo ""
    echo "=========================================="
    echo "BENCHMARK RESULTS"
    echo "=========================================="
    echo "Total Requests: $actual_requests (of $TOTAL_REQUESTS planned)"
    echo "Total Duration: ${total_duration}s"
    echo "Average Request Time: ${avg_time}ms"
    echo ""
    echo "SUCCESS RATE BREAKDOWN:"
    echo "  Successful Requests: ${stats["success"]} ($(echo "scale=2; ${stats["success"]} * 100 / $actual_requests" | bc)%)"
    echo "  Chunked EOF Errors: ${stats["chunked_eof_error"]} ($(echo "scale=2; ${stats["chunked_eof_error"]} * 100 / $actual_requests" | bc)%)"
    echo "  Connection Errors: ${stats["connection_error"]} ($(echo "scale=2; ${stats["connection_error"]} * 100 / $actual_requests" | bc)%)"
    echo "  Timeout Errors: ${stats["timeout_error"]} ($(echo "scale=2; ${stats["timeout_error"]} * 100 / $actual_requests" | bc)%)"
    echo "  Other Errors: ${stats["other_error"]} ($(echo "scale=2; ${stats["other_error"]} * 100 / $actual_requests" | bc)%)"
    echo ""

    # Show timing distribution
    echo "TIMING ANALYSIS:"
    if [ -f errors.log ] && [ -s errors.log ]; then
        echo "Slowest requests (>60s):"
        grep -E "([6-9][0-9]{4}|[0-9]{6,})ms" errors.log | head -5 || echo "  None found"
        echo ""
    fi

    if [ ${stats["chunked_eof_error"]} -gt 0 ]; then
        echo "⚠️  CHUNKED EOF ERRORS DETECTED!"
        echo "This indicates LM Studio is closing connections prematurely during streaming."
        echo "Check errors.log for detailed error information."
        echo ""
    fi

    local success_rate=$(echo "scale=2; ${stats["success"]} * 100 / $actual_requests" | bc)
    if (( $(echo "$success_rate > 95" | bc -l) )); then
        echo "✅ EXCELLENT: High success rate (${success_rate}%)"
    elif (( $(echo "$success_rate > 85" | bc -l) )); then
        echo "⚠️  GOOD: Acceptable success rate (${success_rate}%)"
    else
        echo "❌ POOR: Low success rate (${success_rate}%) - investigate issues"
    fi

    echo ""
    echo "Error details saved to: errors.log"
}

# Function to check if LM Studio is running
check_lmstudio() {
    echo "Checking if LM Studio is running..."

    if curl -s -f "$LMSTUDIO_URL/lmstudio-greeting" > /dev/null 2>&1; then
        echo "✅ LM Studio is running and accessible"
        return 0
    else
        echo "❌ LM Studio is not running or not accessible at $LMSTUDIO_URL"
        echo "Please start LM Studio and ensure the server is running."
        exit 1
    fi
}

# Main execution
main() {
    echo "LM Studio Streaming Benchmark Script"
    echo "===================================="

    # Check prerequisites
    if ! command -v curl &> /dev/null; then
        echo "❌ curl is not installed. Please install curl first."
        exit 1
    fi

    if ! command -v bc &> /dev/null; then
        echo "❌ bc is not installed. Please install bc first."
        exit 1
    fi

    check_lmstudio

    echo ""
    read -p "Ready to start benchmark with $TOTAL_REQUESTS requests. Continue? (y/N): " -n 1 -r
    echo
    if [[ ! $REPLY =~ ^[Yy]$ ]]; then
        echo "Benchmark cancelled."
        exit 0
    fi

    echo ""
    run_benchmark
}

# Handle script interruption
trap 'echo ""; echo "Benchmark interrupted by user"; exit 1' INT

# Run main function
main "$@"
