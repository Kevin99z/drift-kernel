#pragma once
#include "convert.hpp"
#include "../race_io.hpp"

namespace {
namespace web = driftkernel::race;
struct PyObjectView {
 py::dict value;
 bool has(const char* key) const { return value.contains(key); }
 double number(const char* key) const { return field(value,key); }
 bool boolean(const char* key) const { return ::boolean(value[key]); }
 PyObjectView child(const char* key) const { return {object(value[key])}; }
 template<class T> void set(const char* key, T data) { value[key] = data; }
 PyObjectView create(const char* key) { py::dict d; value[key]=d; return {d}; }
 template<class F> void commands(F accept) const {
  for (auto key : array(value["boostCommands"])) accept(string(key));
 }
};
web::Vehicle readVehicle(const py::dict& value) {
 return web::readHistory(PyObjectView{value},parseState(value));
}
py::dict writeVehicle(const web::Vehicle& v,web::Revision revision=web::Revision::current) {
 auto result=serializeState(v.physics);
 web::writeHistory(PyObjectView{result},v,revision);
 return result;
}
web::Frame readFrame(const py::dict& value) {
 return web::readFrame(PyObjectView{value},parseInput(value));
}
}
