# Stack and Heap Memory in C

## Introduction

C programs use two primary memory regions for storing data: the **stack** and the **heap**. Understanding the differences between these two is crucial for writing efficient and bug-free code.

## The Stack

### Characteristics
- **Automatic memory management** - Variables are automatically allocated and deallocated
- **Fast allocation** - Simply moving the stack pointer
- **Limited size** - Typically 1-8 MB depending on the system
- **LIFO structure** - Last In, First Out
- **Local scope** - Variables exist only within their function's scope

### What Goes on the Stack?
- Local variables
- Function parameters
- Return addresses
- Function call information

### Stack Example
```c
#include <stdio.h>

void function_b() {
    int z = 30;  // Allocated on stack
    printf("z = %d, address: %p\n", z, (void*)&z);
}  // z is automatically deallocated here

void function_a() {
    int y = 20;  // Allocated on stack
    printf("y = %d, address: %p\n", y, (void*)&y);
    function_b();
}  // y is automatically deallocated here

int main() {
    int x = 10;  // Allocated on stack
    printf("x = %d, address: %p\n", x, (void*)&x);
    function_a();
    return 0;
}  // x is automatically deallocated here
```

## The Heap

### Characteristics
- **Manual memory management** - Programmer controls allocation and deallocation
- **Slower allocation** - Requires system calls and memory management
- **Larger size** - Limited mainly by available system memory
- **Flexible structure** - Non-contiguous memory blocks
- **Global scope** - Memory persists until explicitly freed

### What Goes on the Heap?
- Dynamically allocated memory via `malloc()`, `calloc()`, `realloc()`
- Data that needs to outlive function scope
- Large data structures
- Variable-size data

### Heap Example
```c
#include <stdio.h>
#include <stdlib.h>

int* create_array(int size) {
    // Allocated on heap - persists after function returns
    int* arr = (int*)malloc(size * sizeof(int));
    if (arr == NULL) return NULL;
    
    for (int i = 0; i < size; i++) {
        arr[i] = i * 10;
    }
    return arr;
}

int main() {
    int* heap_array = create_array(5);
    
    if (heap_array != NULL) {
        printf("Heap array address: %p\n", (void*)heap_array);
        for (int i = 0; i < 5; i++) {
            printf("%d ", heap_array[i]);
        }
        printf("\n");
        
        free(heap_array);  // Must manually free
    }
    return 0;
}
```

## Stack vs Heap Comparison

| Feature | Stack | Heap |
|---------|-------|------|
| **Speed** | Very fast | Slower |
| **Size** | Small (MB) | Large (GB) |
| **Management** | Automatic | Manual |
| **Lifetime** | Function scope | Until freed |
| **Fragmentation** | No | Yes |
| **Allocation** | Compile-time or automatic | Runtime |
| **Access** | Direct | Via pointers |
| **Thread** | Per-thread | Shared |

## Use Cases

### When to Use Stack
```c
#include <stdio.h>

// Simple calculations - use stack
double calculate_area(double radius) {
    double pi = 3.14159;  // Stack: small, local
    return pi * radius * radius;
}

// Small buffers - use stack
void process_string() {
    char buffer[256];  // Stack: known size, temporary
    fgets(buffer, sizeof(buffer), stdin);
    printf("You entered: %s", buffer);
}
```

### When to Use Heap
```c
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

// Large data structures - use heap
typedef struct {
    int id;
    char name[100];
    double scores[1000];  // Large array
} Student;

Student* create_student(int id, const char* name) {
    Student* s = (Student*)malloc(sizeof(Student));
    if (s == NULL) return NULL;
    
    s->id = id;
    strncpy(s->name, name, 99);
    s->name[99] = '\0';
    
    // Initialize scores
    for (int i = 0; i < 1000; i++) {
        s->scores[i] = 0.0;
    }
    
    return s;  // Can return because it's on heap
}

// Dynamic sizing - use heap
int* read_numbers(int* count) {
    printf("How many numbers? ");
    scanf("%d", count);
    
    int* numbers = (int*)malloc(*count * sizeof(int));
    if (numbers == NULL) return NULL;
    
    for (int i = 0; i < *count; i++) {
        printf("Enter number %d: ", i + 1);
        scanf("%d", &numbers[i]);
    }
    
    return numbers;
}
```

## Stack Overflow Example
```c
#include <stdio.h>

// DON'T: Large arrays on stack can cause overflow
void bad_function() {
    int huge_array[1000000];  // ~4MB on stack - may overflow!
    huge_array[0] = 1;
}

// DO: Use heap for large allocations
void good_function() {
    int* huge_array = (int*)malloc(1000000 * sizeof(int));
    if (huge_array == NULL) {
        printf("Allocation failed\n");
        return;
    }
    huge_array[0] = 1;
    free(huge_array);
}

// DON'T: Infinite recursion causes stack overflow
void recursive_function() {
    int x = 1;
    recursive_function();  // No base case!
}
```

## Returning Pointers: Stack vs Heap
```c
#include <stdio.h>
#include <stdlib.h>

// WRONG: Returning pointer to stack variable
int* bad_function() {
    int x = 100;
    return &x;  // DANGEROUS! x is destroyed when function returns
}

// CORRECT: Returning pointer to heap variable
int* good_function() {
    int* x = (int*)malloc(sizeof(int));
    if (x != NULL) {
        *x = 100;
    }
    return x;  // Safe: memory persists after function returns
}

int main() {
    // Bad example
    int* ptr1 = bad_function();
    // *ptr1 now points to invalid memory!
    
    // Good example
    int* ptr2 = good_function();
    if (ptr2 != NULL) {
        printf("Value: %d\n", *ptr2);
        free(ptr2);  // Don't forget to free!
    }
    
    return 0;
}
```

## Memory Layout Visualization
```c
#include <stdio.h>
#include <stdlib.h>

int global_var = 42;  // Global/static memory (data segment)

int main() {
    int stack_var = 10;                    // Stack
    int* heap_var = (int*)malloc(sizeof(int));  // Heap
    *heap_var = 20;
    
    printf("Stack variable address: %p\n", (void*)&stack_var);
    printf("Heap variable address:  %p\n", (void*)heap_var);
    printf("Global variable address: %p\n", (void*)&global_var);
    printf("Function address:       %p\n", (void*)&main);
    
    // Typical output shows:
    // - Stack: high memory addresses
    // - Heap: middle memory addresses
    // - Global: low memory addresses
    // - Code: lowest memory addresses
    
    free(heap_var);
    return 0;
}
```

## Best Practices

1. **Use stack by default** - Faster and automatic cleanup
2. **Use heap when necessary** - Large data, dynamic size, or persistent data
3. **Avoid large stack allocations** - Risk of stack overflow
4. **Don't return addresses of stack variables** - They become invalid
5. **Free heap memory promptly** - Prevent memory leaks
6. **Consider cache locality** - Stack data is more cache-friendly

## Summary

- **Stack**: Fast, automatic, small, local scope - ideal for small, temporary data
- **Heap**: Slower, manual, large, persistent - needed for dynamic or large data
- Choose based on size, lifetime, and scope requirements
