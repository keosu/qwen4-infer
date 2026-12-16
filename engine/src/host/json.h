// Minimal JSON value, parser and serializer (enough for the OpenAI-style API).
// Strings are UTF-8; \uXXXX escapes (incl. surrogate pairs) are decoded.
#pragma once

#include <map>
#include <memory>
#include <string>
#include <vector>

namespace qwen4::json {

struct Value {
    enum class Type { Null, Bool, Number, String, Array, Object } type = Type::Null;
    bool b = false;
    double num = 0;
    std::string str;
    std::vector<Value> arr;
    std::map<std::string, Value> obj;

    bool is_null() const { return type == Type::Null; }
    bool is_string() const { return type == Type::String; }
    bool is_array() const { return type == Type::Array; }
    bool is_object() const { return type == Type::Object; }
    bool has(const std::string& k) const { return type == Type::Object && obj.count(k); }
    const Value& operator[](const std::string& k) const;  // null value if absent

    // typed getters with defaults
    std::string get_string(const std::string& k, const std::string& def = "") const;
    double get_number(const std::string& k, double def) const;
    bool get_bool(const std::string& k, bool def) const;
};

Value parse(const std::string& text);        // throws std::runtime_error on bad input
std::string quote(const std::string& s);     // JSON string literal with escaping

}  // namespace qwen4::json
